pub mod auth;
pub mod config;
pub mod control;
pub mod enclave;
pub mod gateway;
pub mod model;
pub mod transport;
pub mod webrtc;

#[cfg(feature = "desktop")]
use std::sync::Arc;

#[cfg(feature = "desktop")]
use auth::{FirebaseTokenProvider, TokenProvider};
#[cfg(feature = "desktop")]
use config::RunnerConfig;
#[cfg(feature = "desktop")]
use gateway::HttpControlPlane;
#[cfg(feature = "desktop")]
use model::{RunnerMessageRequest, RunnerMessageResponse};
#[cfg(feature = "desktop")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "desktop")]
use tokio::sync::Mutex;
#[cfg(feature = "desktop")]
use control::{poll_until_cancelled, CancellationToken};
#[cfg(feature = "desktop")]
#[cfg(feature = "desktop")]
use std::path::Path;
#[cfg(feature = "desktop")]
use tauri::{Emitter, Manager};

#[cfg(feature = "desktop")]
static LOG_BUFFER: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "desktop")]
pub fn append_log(app: Option<&tauri::AppHandle>, msg: &str) {
    let ts = format!("{:?}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs());
    let entry = format!("[{}] {}", ts, msg);
    println!("{}", entry);
    if let Ok(mut logs) = LOG_BUFFER.lock() {
        logs.push(entry.clone());
        if logs.len() > 1000 {
            logs.remove(0);
        }
    }
    if let Some(app) = app {
        let _ = app.emit("log_event", entry);
    }
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_logs() -> Result<Vec<String>, String> {
    let logs = LOG_BUFFER.lock().map_err(|e| e.to_string())?.clone();
    Ok(logs)
}

#[cfg(feature = "desktop")]
pub struct AppState {
    config: Option<RunnerConfig>,
    config_error: Option<String>,
    token_provider: Option<Arc<FirebaseTokenProvider>>,
    control_cancel: Mutex<Option<CancellationToken>>,
    tenant_id: Mutex<Option<String>>,
    runner_id: Mutex<Option<String>>,
    runner_name: Mutex<Option<String>>,
}

#[cfg(feature = "desktop")]
impl AppState {
    fn from_environment() -> Self {
        match RunnerConfig::from_env() {
            Ok(config) => {
                let provider = Arc::new(FirebaseTokenProvider::new(&config));
                let mut session_tenant = config.tenant_id.clone();
                let mut session_runner = config.runner_id.clone();
                let mut session_runner_name = None;
                if let Ok(entry) = keyring::Entry::new("rti_runner", "session") {
                    if let Ok(data) = entry.get_password() {
                        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data) {
                            if let Some(t) = json.get("tenant_id").and_then(|v| v.as_str()) {
                                session_tenant = Some(t.to_string());
                            }
                            if let Some(r) = json.get("runner_id").and_then(|v| v.as_str()) {
                                session_runner = Some(r.to_string());
                            }
                            if let Some(n) = json.get("runner_name").and_then(|v| v.as_str()) {
                                session_runner_name = Some(n.to_string());
                            }
                        }
                    }
                }
                
                Self {
                    tenant_id: Mutex::new(session_tenant),
                    runner_id: Mutex::new(session_runner),
                    runner_name: Mutex::new(session_runner_name),
                    config: Some(config),
                    config_error: None,
                    token_provider: Some(provider),
                    control_cancel: Mutex::new(None),
                }
            }
            Err(error) => Self {
                config: None,
                config_error: Some(error.to_string()),
                token_provider: None,
                control_cancel: Mutex::new(None),
                tenant_id: Mutex::new(None),
                runner_id: Mutex::new(None),
                runner_name: Mutex::new(None),
            },
        }
    }
}

#[cfg(feature = "desktop")]
#[derive(Serialize)]
struct StatusView {
    configuration_required: bool,
    authenticated: bool,
    tenant_id: Option<String>,
    runner_id: Option<String>,
    runner_name: Option<String>,
    backend_url: Option<String>,
    transport_policy: &'static str,
    model_download: &'static str,
    detail: Option<String>,
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn status(state: tauri::State<'_, AppState>) -> Result<StatusView, String> {
    let mut authenticated = false;
    if let Some(provider) = &state.token_provider {
        authenticated = provider.is_authenticated().await;
    }
    
    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();
    let runner_name = state.runner_name.lock().await.clone();

    Ok(StatusView {
        configuration_required: state.config.is_none(),
        authenticated,
        tenant_id,
        runner_id,
        runner_name,
        backend_url: state
            .config
            .as_ref()
            .map(|config| config.backend_url.to_string()),
        transport_policy: "webrtc-only data plane; Cloudflare STUN only",
        model_download: "placeholder: model downloads are not implemented",
        detail: state.config_error.clone(),
    })
}

#[cfg(feature = "desktop")]
#[derive(Deserialize)]
struct SessionResponse {
    memberships: Vec<MembershipResponse>,
}

#[cfg(feature = "desktop")]
#[derive(Deserialize)]
struct MembershipResponse {
    tenant_id: String,
}

#[cfg(feature = "desktop")]
#[derive(Deserialize)]
struct RegisterResponse {
    runner: RunnerModel,
}

#[cfg(feature = "desktop")]
#[derive(Deserialize)]
struct RunnerModel {
    id: String,
}

#[cfg(feature = "desktop")]
async fn bootstrap_session(state: &AppState, provider: &FirebaseTokenProvider) -> Result<(), String> {
    let token = provider.fresh_token().await.map_err(|e| e.to_string())?;
    let config = state.config.as_ref().unwrap();
    let client = reqwest::Client::new();
    
    // Get Session
    let session_url = format!("{}/auth/session", config.backend_url.as_str().trim_end_matches('/'));
    let session_resp = client.get(&session_url)
        .header("Authorization", format!("Bearer {}", token))
        .send().await.map_err(|e| e.to_string())?;
    if !session_resp.status().is_success() {
        return Err("Failed to fetch session".to_string());
    }
    let session: SessionResponse = session_resp.json().await.map_err(|e| e.to_string())?;
    if session.memberships.is_empty() {
        return Err("User has no memberships".to_string());
    }
    let tenant_id = session.memberships[0].tenant_id.clone();
    
    let runner_name = state.runner_name.lock().await.clone().unwrap_or_else(|| "Desktop Runner".to_string());

    // Register Runner
    let register_url = format!("{}/runners/register", config.backend_url.as_str().trim_end_matches('/'));
    let register_resp = client.post(&register_url)
        .header("Authorization", format!("Bearer {}", token))
        .header("x-rti-tenant-id", &tenant_id)
        .json(&serde_json::json!({ "name": runner_name }))
        .send().await.map_err(|e| e.to_string())?;
    
    if !register_resp.status().is_success() {
        return Err(format!("Failed to register runner: {}", register_resp.status()));
    }
    let register_data: RegisterResponse = register_resp.json().await.map_err(|e| e.to_string())?;
    let runner_id = register_data.runner.id;

    // Store in keyring
    let session_data = serde_json::json!({ "tenant_id": tenant_id, "runner_id": runner_id, "runner_name": runner_name }).to_string();
    if let Ok(entry) = keyring::Entry::new("rti_runner", "session") {
        let _ = entry.set_password(&session_data);
    }
    
    *state.tenant_id.lock().await = Some(tenant_id);
    *state.runner_id.lock().await = Some(runner_id);

    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn set_runner_name(state: tauri::State<'_, AppState>, name: String) -> Result<(), String> {
    *state.runner_name.lock().await = Some(name.clone());
    if let Some(provider) = &state.token_provider {
        if provider.is_authenticated().await {
            let _ = bootstrap_session(&state, provider).await?;
        }
    }
    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn import_asset(app: tauri::AppHandle, path: String) -> Result<(), String> {
    enclave::import_asset(&app, Path::new(&path)).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn list_assets(app: tauri::AppHandle) -> Result<Vec<enclave::AssetMetadata>, String> {
    enclave::list_assets(&app).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn login_via_browser(state: tauri::State<'_, AppState>, app: tauri::AppHandle) -> Result<(), String> {
    use tokio::net::TcpListener;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = TcpListener::bind("127.0.0.1:13337").await.map_err(|e| e.to_string())?;
    
    let url = "http://localhost:8080/login?runner_callback=http://127.0.0.1:13337/callback";
    if let Err(e) = open::that(url) {
        println!("Failed to open browser: {}", e);
    }

    let (mut stream, _) = listener.accept().await.map_err(|e| e.to_string())?;
    
    let mut buf = [0; 4096];
    let n = stream.read(&mut buf).await.map_err(|e| e.to_string())?;
    let req = String::from_utf8_lossy(&buf[..n]);
    
    let mut id_token = String::new();
    let mut refresh_token = String::new();
    if let Some(line) = req.lines().next() {
        if line.starts_with("GET ") {
            let url = line.split_whitespace().nth(1).unwrap_or("");
            if let Some(query) = url.split('?').nth(1) {
                for pair in query.split('&') {
                    let mut parts = pair.split('=');
                    if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                        if k == "token" {
                            id_token = v.to_string();
                        } else if k == "refresh_token" {
                            refresh_token = v.to_string();
                        }
                    }
                }
            }
        }
    }
    
    let response = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html><head><style>body{background:#0b0f1c;color:#fff;font-family:sans-serif;display:grid;place-items:center;height:100vh;margin:0;}h2{color:#8f4dff;}</style></head><body><h2>Login successful!</h2><p>You can close this tab and return to the runner.</p><script>setTimeout(()=>window.close(), 2000);</script></body></html>";
    let _ = stream.write_all(response.as_bytes()).await;
    
    if id_token.is_empty() || refresh_token.is_empty() {
        return Err("Tokens missing in callback".into());
    }
    
    let provider = state.token_provider.as_ref().ok_or_else(|| "Not configured".to_string())?;
    provider.set_tokens(&id_token, &refresh_token).await;
    bootstrap_session(&state, provider).await?;
    start_control_loop_with_handle(&state, app).await;
    
    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn logout(state: tauri::State<'_, AppState>) -> Result<(), String> {
    if let Some(provider) = &state.token_provider {
        provider.logout().await;
    }
    if let Ok(entry) = keyring::Entry::new("rti_runner", "session") {
        let _ = entry.delete_credential();
    }
    *state.tenant_id.lock().await = None;
    *state.runner_id.lock().await = None;
    
    let mut cancel_lock = state.control_cancel.lock().await;
    if let Some(cancel) = cancel_lock.take() {
        cancel.cancel();
    }
    Ok(())
}

/// Prepared for the runner UI/control-plane once Firebase login is available.
/// With placeholder credentials this fails closed before issuing an HTTP call.
#[cfg(feature = "desktop")]
#[tauri::command]
async fn send_metadata(
    state: tauri::State<'_, AppState>,
    client_message_id: String,
    kind: String,
    payload: serde_json::Value,
) -> Result<RunnerMessageResponse, String> {
    let config = state
        .config
        .as_ref()
        .ok_or_else(|| "runner configuration is incomplete".to_string())?;
    let provider = state
        .token_provider
        .as_ref()
        .ok_or_else(|| "runner authentication is unavailable".to_string())?;
    let tenant_id = state.tenant_id.lock().await.clone().ok_or_else(|| "tenant unselected".to_string())?;
    let runner_id = state.runner_id.lock().await.clone().ok_or_else(|| "runner unselected".to_string())?;
    
    let plane = HttpControlPlane::new(config, provider.clone() as Arc<dyn TokenProvider>, tenant_id, runner_id);
    control::post_metadata(
        &plane,
        RunnerMessageRequest {
            client_message_id,
            kind,
            payload,
        },
    )
    .await
    .map_err(|error| error.to_string())
}

#[cfg(feature = "desktop")]
pub fn run() {
    std::thread::spawn(|| {
        start_asset_server_standalone();
    });

    tauri::Builder::default()
        .manage(AppState::from_environment())
        .setup(|app| {
            let app_handle = app.handle().clone();
            
            append_log(Some(&app_handle), "Runner application initialized.");
            
            let app_ctrl = app_handle.clone();
            tauri::async_runtime::spawn(async move {
                let state = app_ctrl.state::<AppState>();
                let state_clone = state.inner();
                if let Some(provider) = &state_clone.token_provider {
                    if provider.is_authenticated().await {
                        append_log(Some(&app_ctrl), "Authenticated session detected. Starting control loops...");
                        let needs_bootstrap = {
                            let t = state_clone.tenant_id.lock().await;
                            let r = state_clone.runner_id.lock().await;
                            t.is_none() || r.is_none()
                        };
                        if needs_bootstrap {
                            append_log(Some(&app_ctrl), "Bootstrapping runner session with backend...");
                            if let Err(e) = bootstrap_session(state_clone, provider).await {
                                append_log(Some(&app_ctrl), &format!("Bootstrap failed: {}", e));
                            }
                        }
                        start_control_loop_with_handle(state_clone, app_ctrl.clone()).await;
                    } else {
                        append_log(Some(&app_ctrl), "No authenticated session. Waiting for user login.");
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![status, login_via_browser, logout, send_metadata, set_runner_name, import_asset, list_assets, get_logs])
        .run(tauri::generate_context!())
        .expect("RTI runner failed to start");
}

pub fn start_asset_server_standalone() {
    use std::net::TcpListener;
    use std::io::{Read, Write, Seek, SeekFrom};
    use std::fs::File;

    println!("[Asset Server] Attempting to bind 127.0.0.1:13338...");
    let listener = match TcpListener::bind("127.0.0.1:13338") {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[Asset Server] Failed to bind 127.0.0.1:13338: {}", e);
            return;
        }
    };
    println!("[Asset Server] Live video range stream server listening on http://127.0.0.1:13338");

    for stream in listener.incoming() {
        let mut socket = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };

        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            let n = match socket.read(&mut buf) {
                Ok(n) if n > 0 => n,
                _ => return,
            };
            let req_str = String::from_utf8_lossy(&buf[..n]);
            let first_line = req_str.lines().next().unwrap_or("");
            let parts: Vec<&str> = first_line.split_whitespace().collect();
            if parts.len() < 2 {
                return;
            }

            let path = parts[1];
            if parts[0] == "OPTIONS" {
                let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Range\r\n\r\n";
                let _ = socket.write_all(resp.as_bytes());
                return;
            }

            let raw_name = path.trim_start_matches("/assets/").trim_start_matches('/');
            let asset_name = raw_name.replace("%20", " ");
            let file_path = match enclave::get_standalone_asset_path(&asset_name) {
                Some(p) => p,
                None => {
                    let resp = "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes());
                    return;
                }
            };

            let mut file = match File::open(&file_path) {
                Ok(f) => f,
                Err(_) => {
                    let resp = "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes());
                    return;
                }
            };

            let total_len = match file.metadata() {
                Ok(m) => m.len(),
                Err(_) => return,
            };

            let mut range_header = None;
            for line in req_str.lines() {
                if line.to_lowercase().starts_with("range:") {
                    range_header = Some(line[6..].trim().to_string());
                    break;
                }
            }

            let (start, end) = if let Some(range_val) = range_header.as_ref() {
                if let Some(bytes_range) = range_val.strip_prefix("bytes=") {
                    let r_parts: Vec<&str> = bytes_range.split('-').collect();
                    let start = r_parts[0].parse::<u64>().unwrap_or(0);
                    let end = if r_parts.len() > 1 && !r_parts[1].is_empty() {
                        r_parts[1].parse::<u64>().unwrap_or(total_len.saturating_sub(1)).min(total_len.saturating_sub(1))
                    } else {
                        total_len.saturating_sub(1)
                    };
                    (start, end)
                } else {
                    (0, total_len.saturating_sub(1))
                }
            } else {
                (0, total_len.saturating_sub(1))
            };

            let content_len = if total_len == 0 { 0 } else { (end - start) + 1 };
            let status_line = if range_header.is_some() {
                "HTTP/1.1 206 Partial Content"
            } else {
                "HTTP/1.1 200 OK"
            };

            let headers = format!(
                "{}\r\n\
                 Content-Type: video/mp4\r\n\
                 Accept-Ranges: bytes\r\n\
                 Content-Range: bytes {}-{}/{}\r\n\
                 Content-Length: {}\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 Access-Control-Expose-Headers: Content-Range, Accept-Ranges, Content-Length\r\n\
                 \r\n",
                status_line, start, end, total_len, content_len
            );

            if socket.write_all(headers.as_bytes()).is_err() {
                return;
            }

            if parts[0] == "HEAD" || total_len == 0 {
                return;
            }

            if file.seek(SeekFrom::Start(start)).is_err() {
                return;
            }

            let mut remaining = content_len;
            let mut chunk_buf = vec![0u8; 128 * 1024];
            while remaining > 0 {
                let to_read = remaining.min(chunk_buf.len() as u64) as usize;
                match file.read(&mut chunk_buf[..to_read]) {
                    Ok(0) => break,
                    Ok(bytes_read) => {
                        if socket.write_all(&chunk_buf[..bytes_read]).is_err() {
                            break;
                        }
                        remaining -= bytes_read as u64;
                    }
                    Err(_) => break,
                }
            }
        });
    }
}

#[cfg(feature = "desktop")]
async fn start_control_loop_with_handle(state: &AppState, app: tauri::AppHandle) {
    let mut cancel_lock = state.control_cancel.lock().await;
    if cancel_lock.is_some() {
        return;
    }
    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();
    
    append_log(Some(&app), &format!("Starting control and signaling loops for tenant={:?}, runner={:?}", tenant_id, runner_id));
    
    if let (Some(config), Some(provider), Some(tenant_id), Some(runner_id)) = (&state.config, &state.token_provider, tenant_id, runner_id) {
        let cancel = CancellationToken::default();
        *cancel_lock = Some(cancel.clone());
        let plane = Arc::new(HttpControlPlane::new(config, provider.clone() as Arc<dyn TokenProvider>, tenant_id.clone(), runner_id.clone()));
        
        let cancel_http = cancel.clone();
        tokio::spawn(async move {
            let _ = poll_until_cancelled(plane, cancel_http).await;
        });
        
        let cancel_sig = cancel.clone();
        let tenant_id_clone = tenant_id.clone();
        let runner_id_clone = runner_id.clone();
        let app_sig = app.clone();
        tokio::spawn(async move {
            let _ = webrtc::start_signaling_loop(app_sig, tenant_id_clone, runner_id_clone, cancel_sig).await;
        });
    }
}
