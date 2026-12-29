use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

use crate::auth::{FirebaseTokenProvider, TokenProvider};
use crate::control::CancellationToken;
#[cfg(feature = "desktop")]
use crate::gateway::{self};
use crate::gateway::HttpControlPlane;
use crate::inference::ffmpeg::resolve_repo_relative_dir;
#[cfg(feature = "desktop")]
use crate::state::{
    append_log, cleanup_session_data_under_guard, commit_staged_session, StagedSessionCommit,
};
use crate::state::{logout_state, AppState, LogAppHandle};
#[cfg(feature = "desktop")]
use crate::session_lifecycle;
use crate::{enclave, hardware, model_store};
#[cfg(feature = "desktop")]
use crate::config;

#[derive(Deserialize)]
pub(crate) struct SessionResponse {
    pub(crate) uid: String,
    pub(crate) memberships: Vec<MembershipResponse>,
}

#[derive(Deserialize)]
pub(crate) struct MembershipResponse {
    pub(crate) tenant_id: String,
}

#[derive(Deserialize)]
struct RegisterResponse {
    runner: RunnerModel,
}

#[derive(Deserialize)]
struct RunnerModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
}

pub async fn bootstrap_session(
    state: &AppState,
    provider: &FirebaseTokenProvider,
    expected_user_uid: Option<&str>,
    expected_epoch: u64,
) -> Result<(), String> {
    let token = provider.fresh_token().await.map_err(|e| e.to_string())?;
    let config = state
        .config
        .as_ref()
        .ok_or_else(|| "Runner configuration is missing".to_string())?;
    let client = &state.http_client;

    let session_url = format!("{}/auth/session", config.backend_url.as_str().trim_end_matches('/'));
    let session_resp = client
        .get(&session_url)
        .header("Authorization", format!("Bearer {}", token))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !session_resp.status().is_success() {
        return Err("Failed to fetch session".to_string());
    }
    let session: SessionResponse = session_resp.json().await.map_err(|e| e.to_string())?;
    if let Some(exp_uid) = expected_user_uid {
        if session.uid != exp_uid {
            return Err(format!(
                "Identity binding violation: session UID {} does not match exchange UID {}",
                session.uid, exp_uid
            ));
        }
    }
    if session.memberships.is_empty() {
        return Err("User has no memberships".to_string());
    }
    let tenant_id = session.memberships[0].tenant_id.clone();
    let owner_uid = session.uid.clone();

    let default_hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "Desktop Runner".to_string());

    let mut runner_name = state.runner_name.lock().await.clone().unwrap_or(default_hostname.clone());

    let existing_runner_id = state.runner_id.lock().await.clone();
    let mut resolved_runner_id = None;

    if let Some(ref r_id) = existing_runner_id {
        let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r_id);
        let patch_resp = client
            .patch(&patch_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .json(&serde_json::json!({ "name": runner_name }))
            .send()
            .await;
        if let Ok(resp) = patch_resp {
            if resp.status().is_success() {
                resolved_runner_id = Some(r_id.clone());
            }
        }
    }

    if resolved_runner_id.is_none() {
        let list_url = format!("{}/runners", config.backend_url.as_str().trim_end_matches('/'));
        let list_resp = client
            .get(&list_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .send()
            .await;

        let explicit_runner_name = std::env::var("RTI_RUNNER_NAME")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .is_some();

        if let Ok(resp) = list_resp {
            if resp.status().is_success() {
                if let Ok(runners) = resp.json::<Vec<RunnerModel>>().await {
                    if let Some(matched) = runners.iter().find(|r| {
                        if explicit_runner_name {
                            r.name.as_deref() == Some(&runner_name)
                        } else {
                            r.name.as_deref() == Some(&runner_name)
                                || r.name.as_deref() == Some(&default_hostname)
                                || r.name.as_deref() == Some("Desktop Runner")
                        }
                    }) {
                        resolved_runner_id = Some(matched.id.clone());
                        if let Some(ref n) = matched.name {
                            runner_name = n.clone();
                        }
                    }
                }
            }
        }
    }

    let collect_loras_for_manifest = |m: &model_store::ModelManifest| -> Vec<String> {
        let mut loras = Vec::new();
        if m.model_id == "minimax-h3" {
            for f in &m.safetensor_files {
                let rel = f
                    .strip_prefix(&m.directory)
                    .ok()
                    .and_then(|p| p.to_str())
                    .unwrap_or("")
                    .replace('\\', "/");
                let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let lower = fname.to_ascii_lowercase();
                if rel.starts_with("loras/") || lower.contains("lora") || lower.contains("turbo") || lower.contains("combat") {
                    if !fname.is_empty() && !loras.iter().any(|x: &String| x == fname) {
                        loras.push(fname.to_string());
                    }
                }
            }
            loras.sort();
        }
        loras
    };

    let runner_id = match resolved_runner_id {
        Some(id) => id,
        None => {
            let store = model_store::ModelStore::new(model_store::ModelStore::default_dir());
            let manifests = store.discover_installed_models();
            let inventory_items: Vec<serde_json::Value> = manifests
                .iter()
                .map(|m| {
                    let quants: Vec<String> = m.available_quants.iter().map(|q| q.quant_id.clone()).collect();
                    let available_loras = collect_loras_for_manifest(m);
                    serde_json::json!({
                        "model_id": m.model_id,
                        "state": "installed",
                        "compatibility_state": "compatible",
                        "quants": quants,
                        "available_loras": available_loras,
                    })
                })
                .collect();

            let (_, lan_port) = crate::lan_server::resolve_bind_addr();
            let lan_url = crate::lan_server::detect_advertise_url(lan_port);
            let register_url = format!("{}/runners/register", config.backend_url.as_str().trim_end_matches('/'));
            let register_resp = client
                .post(&register_url)
                .header("Authorization", format!("Bearer {}", token))
                .header("x-rti-tenant-id", &tenant_id)
                .json(&serde_json::json!({
                    "name": runner_name,
                    "capabilities": { "lan_url": lan_url },
                    "inventory": inventory_items
                }))
                .send()
                .await
                .map_err(|e| e.to_string())?;

            if !register_resp.status().is_success() {
                return Err(format!("Failed to register runner: {}", register_resp.status()));
            }
            let register_data: RegisterResponse = register_resp.json().await.map_err(|e| e.to_string())?;
            register_data.runner.id
        }
    };

    // Synchronize installed model inventory with backend
    {
        let store = model_store::ModelStore::new(model_store::ModelStore::default_dir());
        let manifests = store.discover_installed_models();
        let inventory_items: Vec<serde_json::Value> = manifests
            .iter()
            .map(|m| {
                let quants: Vec<String> = m.available_quants.iter().map(|q| q.quant_id.clone()).collect();
                let available_loras = collect_loras_for_manifest(m);
                serde_json::json!({
                    "model_id": m.model_id,
                    "state": "installed",
                    "compatibility_state": "compatible",
                    "quants": quants,
                    "available_loras": available_loras,
                })
            })
            .collect();

        let auto_unload = state.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed);
        let (_, lan_port) = crate::lan_server::resolve_bind_addr();
        let lan_url = crate::lan_server::detect_advertise_url(lan_port);
        let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), runner_id);
        let _ = client
            .patch(&patch_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .json(&serde_json::json!({
                "name": runner_name,
                "capabilities": { "lan_url": lan_url },
                "inventory": inventory_items,
                "auto_unload_models": auto_unload
            }))
            .send()
            .await;
    }

    let state_guard = state.clone();
    let s_tenant = tenant_id.clone();
    let s_runner = runner_id.clone();
    let s_name = runner_name.clone();
    let s_owner = owner_uid.clone();
    state
        .lifecycle
        .execute_guarded_update(expected_epoch, |_ep| async move {
            let auto_unload = state_guard
                .auto_unload_models
                .load(std::sync::atomic::Ordering::Relaxed);
            let session_data = serde_json::json!({
                "tenant_id": s_tenant,
                "runner_id": s_runner,
                "runner_name": s_name,
                "owner_uid": s_owner,
                "auto_unload_models": auto_unload,
            })
            .to_string();
            state_guard
                .session_store
                .save_session(&session_data)
                .map_err(|e| format!("Failed to save session: {}", e))?;

            *state_guard.tenant_id.lock().await = Some(s_tenant);
            *state_guard.runner_id.lock().await = Some(s_runner);
            *state_guard.runner_name.lock().await = Some(s_name);
            *state_guard.owner_uid.lock().await = Some(s_owner);
            Ok::<(), String>(())
        })
        .await
        .map_err(|e| format!("Application session invalidated during bootstrap; aborting commit: {}", e))?;

    Ok(())
}

#[cfg(feature = "desktop")]
pub async fn login_via_browser_internal(
    state: &AppState,
    app: Option<&tauri::AppHandle>,
) -> Result<(), String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let (lease, cancel_token) = state.lifecycle.begin_login().await;

    let bind_all = std::env::var("RTI_RUNNER_CALLBACK_BIND_ALL")
        .map(|v| v == "true")
        .unwrap_or(false);
    let bind_addr = if bind_all {
        "0.0.0.0:13337"
    } else {
        "127.0.0.1:13337"
    };

    let listener = match TcpListener::bind(bind_addr).await {
        Ok(l) => l,
        Err(e) => return Err(format!("Could not bind auth callback port 13337: {}", e)),
    };

    let verifier_bytes = [
        uuid::Uuid::new_v4().as_bytes().to_vec(),
        uuid::Uuid::new_v4().as_bytes().to_vec(),
    ]
    .concat();
    use base64::Engine;
    let code_verifier = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&verifier_bytes);
    use sha2::{Digest, Sha256};
    let challenge_hash = Sha256::digest(code_verifier.as_bytes());
    let code_challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(challenge_hash);
    let expected_state = format!("st_{}", uuid::Uuid::new_v4().simple());

    let frontend_url_raw = std::env::var("RTI_FRONTEND_URL")
        .or_else(|_| std::env::var("RTI_BACKEND_URL"))
        .unwrap_or_else(|_| {
            state
                .config
                .as_ref()
                .map(|c| c.backend_url.as_str().trim_end_matches('/').to_string())
                .unwrap_or_else(|| "http://localhost:8081".to_string())
        });
    let frontend_url = config::validate_secure_base_url(&frontend_url_raw, "RTI_FRONTEND_URL")
        .map_err(|e| format!("Invalid RTI_FRONTEND_URL: {}", e))?;

    let default_callback = if frontend_url.scheme() == "http" {
        match frontend_url.host_str() {
            Some(h) if h != "localhost" && h != "127.0.0.1" && h != "::1" && h != "[::1]" => {
                if let Ok(ip) = h.parse::<std::net::IpAddr>() {
                    match ip {
                        std::net::IpAddr::V4(v4) if v4.is_private() || v4.is_link_local() => {
                            format!("http://{}:13337/auth/callback", h)
                        }
                        _ => "http://127.0.0.1:13337/auth/callback".to_string(),
                    }
                } else {
                    "http://127.0.0.1:13337/auth/callback".to_string()
                }
            }
            _ => "http://127.0.0.1:13337/auth/callback".to_string(),
        }
    } else {
        "http://127.0.0.1:13337/auth/callback".to_string()
    };

    let callback_raw = match std::env::var("RTI_RUNNER_CALLBACK_URL") {
        Ok(custom) if !custom.trim().is_empty() => {
            let parsed = url::Url::parse(custom.trim())
                .map_err(|e| format!("Invalid RTI_RUNNER_CALLBACK_URL: {}", e))?;
            if parsed.scheme() != "http"
                || parsed.path() != "/auth/callback"
                || !parsed.username().is_empty()
                || parsed.password().is_some()
                || parsed.fragment().is_some()
            {
                return Err("RTI_RUNNER_CALLBACK_URL must be an http://.../auth/callback URL without credentials or fragments".to_string());
            }
            let host = parsed.host_str().unwrap_or("");
            let allowed_host = if host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "[::1]" {
                true
            } else if let Ok(ip) = host.parse::<std::net::IpAddr>() {
                match ip {
                    std::net::IpAddr::V4(v4) => v4.is_loopback() || (bind_all && v4.is_private()),
                    std::net::IpAddr::V6(v6) => v6.is_loopback(),
                }
            } else {
                false
            };
            if !allowed_host {
                return Err("RTI_RUNNER_CALLBACK_URL host must be loopback (or RFC 1918 private IP when RTI_RUNNER_CALLBACK_BIND_ALL=true)".to_string());
            }
            parsed.to_string()
        }
        _ => default_callback,
    };
    let callback_param = url::form_urlencoded::byte_serialize(callback_raw.as_bytes()).collect::<String>();
    let url = format!(
        "{}/login?runner_callback={}&code_challenge={}&state={}",
        frontend_url.as_str().trim_end_matches('/'),
        callback_param,
        code_challenge,
        expected_state
    );

    println!("\n=======================================================");
    println!(" [Auth] Runner Authentication Required");
    println!(" Opening default browser for authentication...");
    println!(" If your browser does not open automatically, visit:");
    println!("   {}", url);
    println!(" Waiting for browser login to complete...");
    println!("=======================================================\n");

    if let Err(e) = open::that(&url) {
        println!(
            "Note: Could not open browser automatically ({}), please open the URL manually.",
            e
        );
    }

    let timeout_secs = std::env::var("RTI_LOGIN_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(3600);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let mut code = String::new();
    let mut received_stream = None;

    while tokio::time::Instant::now() < deadline {
        if cancel_token.cancelled() {
            return Err("Login was cancelled".to_string());
        }
        let remaining = deadline - tokio::time::Instant::now();
        let (mut stream, _) = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = tokio::time::timeout(remaining, listener.accept()) => {
                match res {
                    Ok(Ok(res)) => res,
                    Ok(Err(e)) => {
                        eprintln!("[Auth] Loopback accept error: {}", e);
                        continue;
                    }
                    Err(_) => {
                        return Err(format!("Timed out waiting for browser login callback ({}s)", timeout_secs));
                    }
                }
            }
        };

        let mut req_bytes = Vec::new();
        let mut chunk = [0u8; 1024];
        let mut read_failed = false;
        let conn_deadline = tokio::time::Instant::now() + Duration::from_secs(5);

        while !req_bytes.windows(4).any(|w| w == b"\r\n\r\n") && !req_bytes.windows(2).any(|w| w == b"\n\n") {
            if req_bytes.len() >= 8192 {
                break;
            }
            let rem = match conn_deadline.checked_duration_since(tokio::time::Instant::now()) {
                Some(d) if !d.is_zero() => d,
                _ => {
                    read_failed = true;
                    break;
                }
            };
            let chunk_read = tokio::select! {
                _ = cancel_token.wait_for_cancellation() => {
                    read_failed = true;
                    break;
                }
                res = tokio::time::timeout(rem, stream.read(&mut chunk)) => res,
            };
            match chunk_read {
                Ok(Ok(n)) if n > 0 => req_bytes.extend_from_slice(&chunk[..n]),
                _ => {
                    read_failed = true;
                    break;
                }
            }
        }

        if read_failed || req_bytes.is_empty() {
            continue;
        }

        let req = String::from_utf8_lossy(&req_bytes);
        let first_line = req.lines().next().unwrap_or("");
        let parts: Vec<&str> = first_line.split_whitespace().collect();
        if parts.len() < 2 || parts[0] != "GET" {
            let err_resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Type: text/plain\r\n\r\nMethod Not Allowed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        let host_headers: Vec<&str> = req.lines().filter(|l| l.to_lowercase().starts_with("host:")).collect();
        if host_headers.len() != 1 {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nInvalid Host Header Count";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }
        let host_val = host_headers[0][5..].trim();
        let (host_name, host_port_opt) = if let Some(rest) = host_val.strip_prefix('[') {
            match rest.split_once(']') {
                Some((ip, after)) => {
                    let port = after.strip_prefix(':');
                    (ip, port)
                }
                None => ("", None),
            }
        } else if let Some((h, p)) = host_val.split_once(':') {
            (h, Some(p))
        } else {
            (host_val, None)
        };
        let host_ip_ok = if host_name.eq_ignore_ascii_case("localhost") {
            true
        } else if let Ok(ip) = host_name.parse::<std::net::IpAddr>() {
            match ip {
                std::net::IpAddr::V4(v4) => v4.is_loopback() || (bind_all && v4.is_private()),
                std::net::IpAddr::V6(v6) => v6.is_loopback(),
            }
        } else {
            false
        };
        let is_valid_host = host_ip_ok && host_port_opt == Some("13337");
        if !is_valid_host {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nInvalid Host Header";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        let url_path = parts[1];
        let path_only = url_path.split('?').next().unwrap_or("");
        if path_only != "/auth/callback" {
            let err_resp = "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n\r\nNot Found";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        let mut seen_keys = std::collections::HashSet::new();
        let mut duplicate_key = false;
        let mut req_code = String::new();
        let mut req_state = String::new();

        if let Some(query) = url_path.split('?').nth(1) {
            for (k, v) in url::form_urlencoded::parse(query.as_bytes()) {
                let k_str = k.into_owned();
                let v_str = v.into_owned();
                if !seen_keys.insert(k_str.clone()) {
                    duplicate_key = true;
                    break;
                }
                if k_str == "code" {
                    req_code = v_str;
                } else if k_str == "state" {
                    req_state = v_str;
                }
            }
        }

        if duplicate_key {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nDuplicate Query Parameter";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }
        if req_state.is_empty() || req_state != expected_state {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nState parameter mismatch";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }
        if req_code.is_empty() {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nMissing authorization code";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        code = req_code;
        received_stream = Some(stream);
        break;
    }

    let mut stream = received_stream.ok_or_else(|| "Timed out waiting for browser login callback".to_string())?;
    let config = state.config.as_ref().ok_or_else(|| "Runner configuration missing".to_string())?;
    let exchange_url = format!("{}/auth/runner-exchange", config.backend_url.as_str().trim_end_matches('/'));
    let client = &state.http_client;

    let exchange_and_commit = async {
        let exchange_fut = client
            .post(&exchange_url)
            .json(&serde_json::json!({
                "code": code,
                "code_verifier": code_verifier,
                "state": expected_state,
            }))
            .send();

        let exchange_resp = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = exchange_fut => res.map_err(|e| format!("Failed to contact backend for code exchange: {}", e))?,
        };

        if !exchange_resp.status().is_success() {
            let status = exchange_resp.status();
            let err_resp = format!("HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\n\r\nCode exchange failed: {}", status);
            let _ = stream.write_all(err_resp.as_bytes()).await;
            return Err(format!("Backend code exchange failed with status {}", status));
        }

        #[derive(serde::Deserialize)]
        struct ExchangeBody {
            id_token: String,
            refresh_token: String,
            user_uid: String,
        }

        let tokens: ExchangeBody = exchange_resp.json().await.map_err(|e| e.to_string())?;

        let session_url = format!("{}/auth/session", config.backend_url.as_str().trim_end_matches('/'));
        let session_fut = client
            .get(&session_url)
            .header("Authorization", format!("Bearer {}", tokens.id_token))
            .send();

        let session_resp = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = session_fut => res.map_err(|e| format!("Failed to fetch session: {}", e))?,
        };

        if !session_resp.status().is_success() {
            let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\r\nSession fetch failed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            return Err("Failed to fetch session".to_string());
        }
        let session: SessionResponse = session_resp.json().await.map_err(|e| e.to_string())?;
        if session.uid != tokens.user_uid {
            return Err(format!(
                "Identity binding violation: session UID {} does not match exchange UID {}",
                session.uid, tokens.user_uid
            ));
        }
        if session.memberships.is_empty() {
            return Err("User has no memberships".to_string());
        }
        let tenant_id = session.memberships[0].tenant_id.clone();

        let default_hostname = std::env::var("COMPUTERNAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "Desktop Runner".to_string());
        let mut runner_name = state.runner_name.lock().await.clone().unwrap_or(default_hostname.clone());

        let existing_runner_id = state.runner_id.lock().await.clone();
        let mut resolved_runner_id = None;

        if let Some(ref r_id) = existing_runner_id {
            let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r_id);
            if let Ok(resp) = client
                .patch(&patch_url)
                .header("Authorization", format!("Bearer {}", tokens.id_token))
                .header("x-rti-tenant-id", &tenant_id)
                .json(&serde_json::json!({ "name": runner_name }))
                .send()
                .await
            {
                if resp.status().is_success() {
                    resolved_runner_id = Some(r_id.clone());
                }
            }
        }

        if resolved_runner_id.is_none() {
            let list_url = format!("{}/runners", config.backend_url.as_str().trim_end_matches('/'));
            if let Ok(resp) = client
                .get(&list_url)
                .header("Authorization", format!("Bearer {}", tokens.id_token))
                .header("x-rti-tenant-id", &tenant_id)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(runners) = resp.json::<Vec<RunnerModel>>().await {
                        if let Some(matched) = runners.iter().find(|r| {
                            r.name.as_deref() == Some(&runner_name)
                                || r.name.as_deref() == Some(&default_hostname)
                                || r.name.as_deref() == Some("Desktop Runner")
                        }) {
                            resolved_runner_id = Some(matched.id.clone());
                            if let Some(ref n) = matched.name {
                                runner_name = n.clone();
                            }
                        }
                    }
                }
            }
        }

        let runner_id = match resolved_runner_id {
            Some(id) => id,
            None => {
                let register_url = format!("{}/runners/register", config.backend_url.as_str().trim_end_matches('/'));
                let reg_resp = client
                    .post(&register_url)
                    .header("Authorization", format!("Bearer {}", tokens.id_token))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({ "name": runner_name }))
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !reg_resp.status().is_success() {
                    return Err(format!("Failed to register runner: {}", reg_resp.status()));
                }
                let reg_data: RegisterResponse = reg_resp.json().await.map_err(|e| e.to_string())?;
                reg_data.runner.id
            }
        };

        let provider = state
            .token_provider
            .as_ref()
            .ok_or_else(|| "Token provider not configured".to_string())?;
        let staged = StagedSessionCommit {
            tenant_id: tenant_id.clone(),
            runner_id: runner_id.clone(),
            runner_name: runner_name.clone(),
            owner_uid: tokens.user_uid.clone(),
            id_token: tokens.id_token.clone(),
            refresh_token: tokens.refresh_token.clone(),
        };

        commit_staged_session(state, provider.clone(), lease, staged).await
    };

    let control_token = match tokio::time::timeout_at(deadline, exchange_and_commit).await {
        Ok(Ok(token)) => token,
        Ok(Err(e)) => {
            let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\r\nLogin failed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            let state_cleanup = state.clone();
            let invalidate_res = state
                .lifecycle
                .conditional_invalidate(lease.epoch, |_ep| async move {
                    cleanup_session_data_under_guard(&state_cleanup).await
                })
                .await;
            let final_err = match invalidate_res {
                Ok(_)
                | Err(session_lifecycle::SessionLifecycleError::StaleEpoch { .. })
                | Err(session_lifecycle::SessionLifecycleError::Cancelled) => e,
                Err(session_lifecycle::SessionLifecycleError::Execution(cleanup_err)) => {
                    format!("{}; additionally cleanup failed: {}", e, cleanup_err)
                }
                Err(err) => format!("{}; additionally cleanup error: {}", e, err),
            };
            return Err(final_err);
        }
        Err(_) => {
            let err_resp = "HTTP/1.1 408 Request Timeout\r\nContent-Type: text/plain\r\n\r\nLogin timed out";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            let timeout_err = "Browser login flow timed out before completion".to_string();
            let state_cleanup = state.clone();
            let invalidate_res = state
                .lifecycle
                .conditional_invalidate(lease.epoch, |_ep| async move {
                    cleanup_session_data_under_guard(&state_cleanup).await
                })
                .await;
            let final_err = match invalidate_res {
                Ok(_)
                | Err(session_lifecycle::SessionLifecycleError::StaleEpoch { .. })
                | Err(session_lifecycle::SessionLifecycleError::Cancelled) => timeout_err,
                Err(session_lifecycle::SessionLifecycleError::Execution(cleanup_err)) => {
                    format!("{}; additionally cleanup failed: {}", timeout_err, cleanup_err)
                }
                Err(err) => format!("{}; additionally cleanup error: {}", timeout_err, err),
            };
            return Err(final_err);
        }
    };

    let response_body = "<html><head><style>body{background:#0b0f1c;color:#fff;font-family:sans-serif;display:grid;place-items:center;height:100vh;margin:0;}h2{color:#8f4dff;}</style></head><body><h2>Login successful!</h2><p>You can close this tab and return to the runner.</p><script>setTimeout(()=>window.close(), 2000);</script></body></html>";
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Frame-Options: DENY\r\n\r\n{}",
        response_body.len(),
        response_body
    );
    let _ = stream.write_all(response.as_bytes()).await;

    println!("\n[Auth] Authentication successful! Credentials stored in OS keyring.");
    append_log(app, "Authenticated successfully via browser loopback.");

    if let Some(app_handle) = app {
        start_control_loop_with_handle(state, app_handle.clone(), control_token, lease.epoch).await;
    }

    Ok(())
}

#[cfg(feature = "desktop")]
pub fn run_login_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        let state = AppState::from_environment();
        if let Err(e) = login_via_browser_internal(&state, None).await {
            eprintln!("[Auth Error] {}", e);
            std::process::exit(1);
        } else {
            println!("[Auth] Done. You can now start the runner with: .\\scripts\\run-tauri.ps1 -Headless");
        }
    });
}

pub fn run_logout_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        let state = AppState::from_environment();
        match logout_internal(&state, None).await {
            Ok(()) => {
                println!("[Auth] Stored credentials and session cleared.");
            }
            Err(e) => {
                eprintln!("[Auth Error] Persistent logout was incomplete: {}", e);
                std::process::exit(1);
            }
        }
    });
}

pub fn run_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        println!("=======================================================");
        println!("  RTI GPU Runner (Native CLI / Headless Daemon)");
        println!("=======================================================");
        let state = AppState::from_environment();
        let provider = match state.token_provider.as_ref() {
            Some(p) => p.clone(),
            None => {
                eprintln!("[Runner Error] Token provider not configured. Check environment variables.");
                std::process::exit(1);
            }
        };

        let snapshot_res = state
            .lifecycle
            .snapshot_active(|_epoch| async {
                let t = state.tenant_id.lock().await.clone();
                let r = state.runner_id.lock().await.clone();
                Ok::<bool, String>(t.is_none() || r.is_none())
            })
            .await;

        let (startup_epoch, _needs_bootstrap) = match snapshot_res {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[Runner Error] Failed to snapshot lifecycle: {}", e);
                std::process::exit(1);
            }
        };

        if !provider.is_authenticated().await {
            if let Ok(refresh_token) = std::env::var("RTI_RUNNER_REFRESH_TOKEN") {
                let trimmed = refresh_token.trim().to_string();
                if !trimmed.is_empty() {
                    let uid = std::env::var("RTI_RUNNER_UID")
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "local-user".to_string());
                    println!("[Auth] Validating configured RTI_RUNNER_REFRESH_TOKEN for uid={}...", uid);
                    if let Err(e) = provider.validate_and_persist_credentials("", &trimmed, &uid).await {
                        eprintln!("[Auth Error] Token validation failed: {}", e);
                        std::process::exit(1);
                    }
                }
            }
        }

        if !provider.is_authenticated().await {
            #[cfg(feature = "desktop")]
            {
                println!("[Auth] No active session found in store. Running browser login...");
                if let Err(e) = login_via_browser_internal(&state, None).await {
                    eprintln!("[Auth Error] Login failed: {}", e);
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "desktop"))]
            {
                eprintln!("[Auth Error] No stored credentials found and RTI_RUNNER_REFRESH_TOKEN is not set.");
                std::process::exit(1);
            }
        }

        if let Err(e) = ensure_bootstrap_models_from_env().await {
            eprintln!("[Models Error] Automatic model bootstrap failed: {}", e);
            std::process::exit(1);
        }

        let expected_uid = provider.expected_uid().await;
        if let Err(e) = bootstrap_session(&state, &provider, expected_uid.as_deref(), startup_epoch).await {
            eprintln!("[Auth Error] Bootstrap failed: {}", e);
            std::process::exit(1);
        }

        let current_epoch = state.lifecycle.current_epoch().await;
        let control_token = match state.lifecycle.activate_restored_session::<String>(current_epoch).await {
            Ok((_epoch, token)) => token,
            Err(_) => CancellationToken::default(),
        };

        let cancel_on_signal = control_token.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                println!("\n[Runner] Shutdown signal received. Cancelling active loops...");
                cancel_on_signal.cancel();
            }
        });

        let tenant_id = state.tenant_id.lock().await.clone().unwrap_or_else(|| "default-tenant".to_string());
        let runner_id = state.runner_id.lock().await.clone().unwrap_or_else(|| "default-runner".to_string());
        let runner_name = state.runner_name.lock().await.clone().unwrap_or_else(|| "unknown".to_string());
        let owner_uid = state
            .owner_uid
            .lock()
            .await
            .clone()
            .or_else(|| expected_uid.clone())
            .unwrap_or_else(|| "local-user".to_string());
        let config = state.config.as_ref().unwrap();

        let (bind_addr, lan_port) = crate::lan_server::resolve_bind_addr();
        let advertise_url = crate::lan_server::detect_advertise_url(lan_port);
        let enclave_dir = crate::enclave::get_enclave_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("rti_assets"));
        let local_store = Arc::new(crate::control::LocalRunnerStore::new(
            enclave_dir.join("runner_state.json"),
        ));
        let plane = Arc::new(HttpControlPlane::new(
            config,
            provider.clone() as Arc<dyn TokenProvider>,
            tenant_id.clone(),
            runner_id.clone(),
            state.auto_unload_models.clone(),
        ));
        let local_plane = Arc::new(crate::control::LocalControlPlane::new(
            local_store.clone(),
            Some(plane.clone()),
        ));
        let gpu_semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let firebase_api_key = std::env::var("RTI_FIREBASE_API_KEY")
            .ok()
            .or_else(|| Some(config.firebase_api_key.clone()));
        let lan_secret = std::env::var("RTI_LAN_SECRET").ok();

        let lan_cfg = Arc::new(crate::lan_server::LanServerConfig {
            bind_addr: bind_addr.clone(),
            advertise_url: advertise_url.clone(),
            runner_id: runner_id.clone(),
            runner_name: runner_name.clone(),
            owner_uid,
            firebase_api_key,
            lan_secret,
            assets_dir: enclave_dir,
            local_store,
            local_plane,
            gpu_semaphore,
        });

        match crate::lan_server::start_lan_server(lan_cfg, control_token.clone()).await {
            Ok(bound) => println!("[Runner] Direct LAN HTTP server listening on http://{bound} (advertising {advertise_url})"),
            Err(e) => {
                eprintln!("[Runner Error] {e}");
                std::process::exit(1);
            }
        }

        println!("[Runner] Directory: {} (zero WebSockets, zero cloud relay)", config.backend_url);
        println!("[Runner] Name: {}, Tenant ID: {}, Runner ID: {}", runner_name, tenant_id, runner_id);

        // Simple 60s directory heartbeat (keeps lan_url & last_seen_at fresh; zero job/prompt data).
        let hb_client = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let hb_url = format!("{}/runners/{}/heartbeat", config.backend_url.as_str().trim_end_matches('/'), runner_id);
        loop {
            if let Ok(tok) = provider.fresh_token().await {
                let _ = hb_client
                    .post(&hb_url)
                    .header("Authorization", format!("Bearer {}", tok))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({
                        "status": "online",
                        "capabilities": { "lan_url": advertise_url }
                    }))
                    .send()
                    .await;
            }
            tokio::select! {
                _ = control_token.wait_for_cancellation() => break,
                _ = tokio::time::sleep(Duration::from_secs(60)) => {}
            }
        }
    });
}

pub async fn logout_internal(state: &AppState, app: Option<&LogAppHandle>) -> Result<(), String> {
    let res = logout_state(state).await;
    #[cfg(feature = "desktop")]
    if let Some(app) = app {
        use tauri::Emitter;
        let _ = app.emit("session_invalidated", ());
    }
    #[cfg(not(feature = "desktop"))]
    let _ = app;
    res
}

fn effective_storage_model_id<'a>(model_id: &'a str, filename: Option<&str>) -> &'a str {
    let canonical = hardware::canonical_storage_model_id(model_id);
    if canonical == "minimax-h3-fastvideo" {
        if let Some(fname) = filename {
            if matches!(
                fname,
                "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
                    | "minimax_h3_video_vae_int8_convrot.safetensors"
                    | "minimax_h3_audio_vae_fp32.safetensors"
            ) {
                return "minimax-h3";
            }
        }
    }
    canonical
}

fn resolve_model_download_dir(model_id: &str, enclave_dir: &Path) -> PathBuf {
    let storage_id = hardware::canonical_storage_model_id(model_id);
    if std::env::var("RTI_MODELS_DIR")
        .ok()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
    {
        let base = model_store::ModelStore::default_dir();
        let dir = base.join(storage_id);
        let _ = std::fs::create_dir_all(&dir);
        return dir;
    }
    let dir = hardware::get_models_directory(enclave_dir).join(storage_id);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub(crate) fn resolve_model_mirror_url(rel_path: &str) -> Option<(String, Option<String>)> {
    let mirror = std::env::var("RTI_MODEL_MIRROR_URL").ok()?;
    let mirror_trimmed = mirror.trim().trim_end_matches('/');
    if mirror_trimmed.is_empty() {
        return None;
    }
    let backend_url = std::env::var("RTI_BACKEND_URL").unwrap_or_default();
    let backend_trimmed = backend_url.trim().trim_end_matches('/');
    let expected_backend_mirror = if !backend_trimmed.is_empty() {
        format!("{}/models-cache", backend_trimmed)
    } else {
        String::new()
    };
    let is_trusted_backend_mirror = !expected_backend_mirror.is_empty()
        && (mirror_trimmed == expected_backend_mirror
            || mirror_trimmed.starts_with(&(expected_backend_mirror.clone() + "/")));
    let is_trusted_hf = mirror_trimmed.starts_with("https://huggingface.co/");
    if !is_trusted_backend_mirror && !is_trusted_hf {
        eprintln!("[Download Warn] Ignoring untrusted RTI_MODEL_MIRROR_URL: {}", mirror_trimmed);
        return None;
    }
    let rel = rel_path.trim_start_matches('/');
    let full = format!("{}/{}", mirror_trimmed, rel);
    let bearer = if is_trusted_backend_mirror {
        let env_token = std::env::var("RTI_RUNNER_REFRESH_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        if let Some(tok) = env_token {
            Some(tok)
        } else {
            let allow_test_auth = std::env::var("RTI_ALLOW_TEST_AUTH")
                .ok()
                .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                .unwrap_or(false)
                || cfg!(test);
            if allow_test_auth {
                let uid = std::env::var("RTI_RUNNER_UID").unwrap_or_else(|_| "local-user".to_string());
                Some(format!("test-token:{}", uid.trim()))
            } else {
                None
            }
        }
    } else {
        None
    };
    Some((full, bearer))
}

async fn download_json_config_if_missing(
    client: &reqwest::Client,
    url: &str,
    mirror_rel_path: &str,
    dest: &Path,
) -> Result<(), String> {
    if dest.exists() {
        return Ok(());
    }
    if !url.starts_with("https://huggingface.co/") {
        return Err(format!("Untrusted config download URL: {}", url));
    }
    let file_name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !file_name.ends_with(".json") {
        return Err(format!(
            "Only .json tokenizer/config files allowed outside .safetensors weights: {}",
            file_name
        ));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config dir: {}", e))?;
    }

    let mut resp_opt = None;
    if let Some((mirror_url, bearer)) = resolve_model_mirror_url(mirror_rel_path) {
        let mut req = client.get(&mirror_url);
        if let Some(tok) = bearer {
            req = req.bearer_auth(tok);
        }
        if let Ok(r) = req.send().await {
            if r.status().is_success() {
                resp_opt = Some(r);
            }
        }
    }

    let resp = match resp_opt {
        Some(r) => r,
        None => {
            let r = client
                .get(url)
                .send()
                .await
                .map_err(|e| format!("Failed downloading {}: {}", file_name, e))?;
            if !r.status().is_success() {
                return Err(format!("HTTP {} downloading {}", r.status(), file_name));
            }
            r
        }
    };
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("Stream error reading {}: {}", file_name, e))?;
    let part = dest.with_extension("json.part");
    std::fs::write(&part, &bytes).map_err(|e| format!("Failed writing {}: {}", file_name, e))?;
    std::fs::rename(&part, dest).map_err(|e| format!("Failed finalizing {}: {}", file_name, e))?;
    println!("[Download] Saved tokenizer/config asset: {}", dest.display());
    Ok(())
}

async fn ensure_model_tokenizer_assets(
    client: &reqwest::Client,
    model_id: &str,
    target_dir: &Path,
) -> Result<(), String> {
    if matches!(
        model_id,
        "minimax-h3"
            | "minimax-h3-pi-2step-dwd"
            | "minimax-h3-pi-4step-dwd"
            | "minimax-h3-ref2va-turbo-4step"
            | "minimax-h3-ref2va-turbo-8step"
            | "minimax-h3-fastvideo"
    ) {
        let tok_dir = target_dir.join("tokenizer");
        for fname in ["tokenizer.json", "tokenizer_config.json"] {
            let url = format!("https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/resolve/main/{}", fname);
            let rel = format!("minimax-h3/tokenizer/{}", fname);
            download_json_config_if_missing(client, &url, &rel, &tok_dir.join(fname)).await?;
        }
    } else if model_id == "ming-3.0-tts-0.5b" {
        for fname in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ] {
            let url = format!("https://huggingface.co/spaces/neilrao42/rti-models/resolve/main/ming-3.0-tts-0.5b/{}", fname);
            let rel = format!("ming-3.0-tts-0.5b/{}", fname);
            download_json_config_if_missing(client, &url, &rel, &target_dir.join(fname)).await?;
        }
    } else if model_id == "ace-step-1.5" {
        let json_assets = [
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/Qwen3-Embedding-0.6B/tokenizer.json",
                "ace-step-1.5/tokenizer.json",
                "tokenizer.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/Qwen3-Embedding-0.6B/config.json",
                "ace-step-1.5/qwen_config.json",
                "qwen_config.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/acestep-v15-turbo/config.json",
                "ace-step-1.5/dit_config.json",
                "dit_config.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/vae/config.json",
                "ace-step-1.5/vae_config.json",
                "vae_config.json",
            ),
        ];
        for (url, rel, dest_name) in json_assets {
            download_json_config_if_missing(client, url, rel, &target_dir.join(dest_name)).await?;
        }
    }
    Ok(())
}

pub async fn download_model_core(model_id: String, quant_id: String) -> Result<String, String> {
    model_store::ModelStore::sanitize_model_id(&model_id).map_err(|e| e.to_string())?;
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    let catalog = hardware::get_model_catalog(&specs, &enclave_dir);

    let model = catalog
        .models
        .iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| format!("Model not found in catalog: {}", model_id))?;
    let quant = model
        .quants
        .iter()
        .find(|q| q.quant_id == quant_id)
        .ok_or_else(|| format!("Quant not found in model: {}", quant_id))?;

    if !quant.filename.ends_with(".safetensors") {
        return Err("Security Violation: ONLY .safetensors file format is permitted across RTI.".to_string());
    }

    let storage_id = effective_storage_model_id(&model_id, Some(&quant.filename));
    let models_dir = resolve_model_download_dir(storage_id, &enclave_dir);
    let client = reqwest::Client::builder()
        .use_rustls_tls()
        .connect_timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| format!("Failed to initialize HTTP client: {}", e))?;

    ensure_model_tokenizer_assets(&client, &model_id, &models_dir).await?;

    let target = models_dir.join(&quant.filename);
    model_store::ModelStore::validate_safetensors_extension(&target).map_err(|e| e.to_string())?;

    if target.exists() {
        model_store::ModelStore::validate_safetensors_binary_header(&target).map_err(|e| e.to_string())?;
        return Ok(format!(
            "Safetensors model weight {} is already downloaded at {}",
            quant.filename,
            target.display()
        ));
    }

    let flat_legacy = hardware::get_models_directory(&enclave_dir).join(&quant.filename);
    if flat_legacy.exists() {
        model_store::ModelStore::validate_safetensors_binary_header(&flat_legacy).map_err(|e| e.to_string())?;
        return Ok(format!(
            "Safetensors model weight {} is already cached at {}",
            quant.filename,
            flat_legacy.display()
        ));
    }

    if let Some(repo_models) = resolve_repo_relative_dir("models") {
        let repo_target = repo_models.join(storage_id).join(&quant.filename);
        if repo_target.exists() {
            model_store::ModelStore::validate_safetensors_binary_header(&repo_target)
                .map_err(|e| e.to_string())?;
            return Ok(format!(
                "Safetensors model weight {} is already cached at {}",
                quant.filename,
                repo_target.display()
            ));
        }
    }

    if !quant.download_url.starts_with("https://huggingface.co/") {
        return Err(format!("Untrusted model download URL: {}", quant.download_url));
    }

    println!(
        "[Download] Fetching {} ({:.2} GB) -> {}...",
        quant.filename,
        quant.size_gb,
        target.display()
    );
    let part_path = models_dir.join(format!("{}.part", quant.filename));
    if let Some(parent) = part_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create download dir: {}", e))?;
    }

    let mirror_rel = format!("{}/{}", storage_id, quant.filename);
    let mut mirror_resp_opt = None;
    if let Some((mirror_url, bearer)) = resolve_model_mirror_url(&mirror_rel) {
        let mut req = client.get(&mirror_url);
        if let Some(tok) = bearer {
            req = req.bearer_auth(tok);
        }
        if let Ok(r) = req.send().await {
            if r.status().is_success() {
                println!("[Download] Using LAN model mirror: {}", mirror_url);
                mirror_resp_opt = Some(r);
            }
        }
    }

    let mut resp = match mirror_resp_opt {
        Some(r) => r,
        None => {
            let r = client
                .get(&quant.download_url)
                .send()
                .await
                .map_err(|e| format!("Failed to initiate download for {}: {}", quant.filename, e))?;
            if !r.status().is_success() {
                return Err(format!(
                    "Download failed with HTTP status {} for {}",
                    r.status(),
                    quant.filename
                ));
            }
            r
        }
    };

    let total_bytes = resp.content_length();
    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Failed to create temporary download file: {}", e))?;

    use tokio::io::AsyncWriteExt;
    let mut downloaded: u64 = 0;
    let mut next_log_bytes: u64 = 512 * 1024 * 1024;
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Network stream error while downloading {}: {}", quant.filename, e))?
    {
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Disk write error while downloading {}: {}", quant.filename, e))?;
        downloaded += chunk.len() as u64;
        if downloaded >= next_log_bytes {
            let dl_gb = downloaded as f64 / (1024.0 * 1024.0 * 1024.0);
            if let Some(tot) = total_bytes {
                let tot_gb = tot as f64 / (1024.0 * 1024.0 * 1024.0);
                println!("[Download] {}: {:.2} / {:.2} GiB", quant.filename, dl_gb, tot_gb);
            } else {
                println!("[Download] {}: {:.2} GiB downloaded...", quant.filename, dl_gb);
            }
            next_log_bytes += 512 * 1024 * 1024;
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Failed to flush downloaded file {}: {}", quant.filename, e))?;
    drop(file);

    if let Err(e) = model_store::ModelStore::validate_safetensors_binary_header(&part_path) {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!("Downloaded file failed SafeTensors validation: {}", e));
    }

    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create model dir: {}", e))?;
    }
    std::fs::rename(&part_path, &target)
        .map_err(|e| format!("Failed to finalize model file {}: {}", quant.filename, e))?;

    println!("[Download] Verified SafeTensors weight ready: {}", target.display());
    Ok(format!(
        "Successfully downloaded and verified safetensors model: {}",
        quant.filename
    ))
}

pub async fn install_model_family_core(
    family: String,
    quant_override: Option<String>,
    include_studio_tier: bool,
) -> Result<String, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    let plan = hardware::get_auto_download_plan(&family, &specs, &enclave_dir)?;

    if let Some(q_id) = quant_override {
        let res = download_model_core(plan.family.clone(), q_id).await?;
        println!("[Models] {}", res);
    } else {
        let res = download_model_core(plan.family.clone(), plan.fast_prototyping_quant.quant_id.clone()).await?;
        println!("[Models] {}", res);

        if include_studio_tier && plan.studio_quality_quant.quant_id != plan.fast_prototyping_quant.quant_id {
            let res2 =
                download_model_core(plan.family.clone(), plan.studio_quality_quant.quant_id.clone()).await?;
            println!("[Models] {}", res2);
        }
    }

    for comp in &plan.companion_files {
        let res_comp = download_model_core(plan.family.clone(), comp.quant_id.clone()).await?;
        println!("[Models] {}", res_comp);
    }

    Ok(format!(
        "Successfully installed {} model family (base={} + {} companion(s)).",
        plan.family,
        plan.fast_prototyping_quant.precision,
        plan.companion_files.len()
    ))
}

pub async fn ensure_bootstrap_models_from_env() -> Result<(), String> {
    let raw = std::env::var("RTI_BOOTSTRAP_MODELS")
        .or_else(|_| std::env::var("RTI_AUTO_DOWNLOAD_MODELS"))
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    for entry in trimmed.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let (family, quant_override) = match entry.split_once(':') {
            Some((f, q)) if !q.trim().is_empty() => (f.trim(), Some(q.trim().to_string())),
            _ => (entry, None),
        };
        println!(
            "[Models] Ensuring safetensors model family '{}' (quant={:?}) is present in persistent storage...",
            family, quant_override
        );
        let msg = install_model_family_core(family.to_string(), quant_override, false).await?;
        println!("[Models] {}", msg);
    }
    Ok(())
}

pub fn run_download_model_cli(model_id: &str, quant_id: &str) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        match download_model_core(model_id.to_string(), quant_id.to_string()).await {
            Ok(msg) => println!("[Download] {}", msg),
            Err(e) => {
                eprintln!("[Download Error] {}", e);
                std::process::exit(1);
            }
        }
    });
}

pub fn run_install_model_cli(family: &str, quant_id: Option<&str>) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        match install_model_family_core(family.to_string(), quant_id.map(|s| s.to_string()), false).await {
            Ok(msg) => println!("[Models] {}", msg),
            Err(e) => {
                eprintln!("[Models Error] {}", e);
                std::process::exit(1);
            }
        }
    });
}

pub fn start_asset_server_standalone() {
    eprintln!("[Asset Server] Standalone HTTP loopback server (port 13338) is disabled in accordance with RTI security policy. All asset access must use authorized WebRTC data plane channels.");
}

#[cfg(feature = "desktop")]
pub(crate) async fn start_control_loop_with_handle(
    state: &AppState,
    app: tauri::AppHandle,
    cancel: CancellationToken,
    run_epoch: u64,
) {
    use tauri::Emitter;

    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();

    append_log(
        Some(&app),
        &format!(
            "Starting control and signaling loops for tenant={:?}, runner={:?}",
            tenant_id, runner_id
        ),
    );

    if let (Some(config), Some(provider), Some(tenant_id), Some(runner_id)) =
        (&state.config, &state.token_provider, tenant_id, runner_id)
    {
        let plane = Arc::new(HttpControlPlane::new(
            config,
            provider.clone() as Arc<dyn TokenProvider>,
            tenant_id.clone(),
            runner_id.clone(),
            state.auto_unload_models.clone(),
        ));

        let (bind_addr, lan_port) = crate::lan_server::resolve_bind_addr();
        let advertise_url = crate::lan_server::detect_advertise_url(lan_port);
        let enclave_dir = crate::enclave::get_enclave_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("rti_assets"));
        let local_store = Arc::new(crate::control::LocalRunnerStore::new(
            enclave_dir.join("runner_state.json"),
        ));
        let local_plane = Arc::new(crate::control::LocalControlPlane::new(
            local_store.clone(),
            Some(plane.clone()),
        ));
        let gpu_semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let firebase_api_key = std::env::var("RTI_FIREBASE_API_KEY")
            .ok()
            .or_else(|| Some(config.firebase_api_key.clone()));
        let lan_secret = std::env::var("RTI_LAN_SECRET").ok();

        let cancel_lan = cancel.clone();
        let tenant_id_clone = tenant_id.clone();
        let runner_id_clone = runner_id.clone();
        let app_lan = app.clone();
        let state_lan = state.clone();
        let config_lan = config.clone();
        let provider_lan = provider.clone();
        let runner_name_lan = state.runner_name.lock().await.clone().unwrap_or_else(|| runner_id.clone());
        let advertise_hb = advertise_url.clone();
        tokio::spawn(async move {
            let mut owner_uid = state_lan.owner_uid.lock().await.clone().unwrap_or_default();
            if owner_uid.is_empty() {
                if let Ok(token) = provider_lan.fresh_token().await {
                    let session_url =
                        format!("{}/auth/session", config_lan.backend_url.as_str().trim_end_matches('/'));
                    if let Ok(resp) = state_lan
                        .http_client
                        .get(&session_url)
                        .header("Authorization", format!("Bearer {}", token))
                        .send()
                        .await
                    {
                        if let Ok(sess) = resp.json::<SessionResponse>().await {
                            let state_guard = state_lan.clone();
                            let s_uid = sess.uid.clone();
                            let _ = state_lan
                                .lifecycle
                                .execute_guarded_update::<_, _, (), String>(run_epoch, |_ep| async move {
                                    *state_guard.owner_uid.lock().await = Some(s_uid.clone());
                                    Ok(())
                                })
                                .await;
                            owner_uid = sess.uid;
                        }
                    }
                }
            }

            let lan_cfg = Arc::new(crate::lan_server::LanServerConfig {
                bind_addr,
                advertise_url: advertise_url.clone(),
                runner_id: runner_id_clone.clone(),
                runner_name: runner_name_lan,
                owner_uid,
                firebase_api_key,
                lan_secret,
                assets_dir: enclave_dir,
                local_store,
                local_plane,
                gpu_semaphore,
            });
            match crate::lan_server::start_lan_server(lan_cfg, cancel_lan.clone()).await {
                Ok(bound) => append_log(
                    Some(&app_lan),
                    &format!("Direct LAN HTTP server listening on http://{bound} (advertising {advertise_url})"),
                ),
                Err(e) => append_log(Some(&app_lan), &format!("LAN HTTP server error: {e}")),
            }

            let hb_url = format!(
                "{}/runners/{}/heartbeat",
                config_lan.backend_url.as_str().trim_end_matches('/'),
                runner_id_clone
            );
            loop {
                if let Ok(tok) = provider_lan.fresh_token().await {
                    let _ = state_lan
                        .http_client
                        .post(&hb_url)
                        .header("Authorization", format!("Bearer {}", tok))
                        .header("x-rti-tenant-id", &tenant_id_clone)
                        .json(&serde_json::json!({
                            "status": "online",
                            "capabilities": { "lan_url": advertise_hb }
                        }))
                        .send()
                        .await;
                }
                tokio::select! {
                    _ = cancel_lan.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(Duration::from_secs(60)) => {}
                }
            }
        });
    }
}

/// CLI entrypoint for peer-to-peer WebRTC DataChannel asset staging (`rti-runner upload`).
/// Zero media bytes traverse the RTI MCP server.
pub fn run_upload_cli(
    file_path: &str,
    asset_id: &str,
    runner_ids: &[String],
    all_runners: bool,
    normalize_audio_32k: bool,
) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        let state = AppState::from_environment();
        let config = match state.config.as_ref() {
            Some(c) => c.clone(),
            None => {
                eprintln!("[Upload Error] Runner configuration missing.");
                std::process::exit(1);
            }
        };
        let provider = match state.token_provider.as_ref() {
            Some(p) => p.clone(),
            None => {
                eprintln!("[Upload Error] Authentication provider not configured.");
                std::process::exit(1);
            }
        };
        let token = match provider.fresh_token().await {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[Upload Error] Not authenticated ({e}). Run `rti-runner login` first.");
                std::process::exit(1);
            }
        };

        let mut target_ids: Vec<String> = runner_ids
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        if target_ids.is_empty() || all_runners {
            let client = reqwest::Client::new();
            let list_url = format!("{}/runners", config.backend_url.as_str().trim_end_matches('/'));
            match client
                .get(&list_url)
                .header("Authorization", format!("Bearer {token}"))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(runners) = resp.json::<Vec<serde_json::Value>>().await {
                        let online: Vec<String> = runners
                            .iter()
                            .filter(|r| r.get("status").and_then(|v| v.as_str()) == Some("online"))
                            .filter_map(|r| r.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
                            .collect();
                        if all_runners {
                            target_ids = online;
                        } else if let Some(first) = online.into_iter().next() {
                            target_ids.push(first);
                        }
                    }
                }
                Ok(resp) => {
                    eprintln!("[Upload Error] Failed to list runners (HTTP {})", resp.status());
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("[Upload Error] Failed to query runners: {e}");
                    std::process::exit(1);
                }
            }
        }

        if target_ids.is_empty() {
            eprintln!("[Upload Error] No online target runner found.");
            std::process::exit(1);
        }

        let local_path = std::path::Path::new(file_path);
        for target_id in &target_ids {
            println!(
                "[WebRTC Upload] Streaming '{}' -> runner '{}' as '{}' (P2P DataChannel, zero server bandwidth)...",
                local_path.display(),
                target_id,
                asset_id
            );
            match crate::webrtc::upload_file_via_webrtc(
                &config.backend_url,
                &token,
                target_id,
                local_path,
                asset_id,
                normalize_audio_32k,
            )
            .await
            {
                Ok(receipt) => {
                    println!(
                        "[WebRTC Upload] OK runner={} asset={} bytes={} sha256={} normalized={:?}",
                        receipt.runner_id,
                        receipt.asset_id,
                        receipt.bytes_sent,
                        receipt.sha256,
                        receipt.normalized_id
                    );
                }
                Err(e) => {
                    eprintln!("[WebRTC Upload Error] runner={} failed: {e}", target_id);
                    std::process::exit(1);
                }
            }
        }
    });
}
