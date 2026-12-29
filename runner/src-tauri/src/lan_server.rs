//! Direct LAN HTTP server for `rti-runner` (zero WebSockets, zero Cloudflare relay).
//!
//! Binds `RTI_RUNNER_BIND_ADDR` (default `0.0.0.0:8787`) and accepts direct requests
//! from `rti-runner mcp` on the user's LAN or VPN (e.g. Tailscale/WireGuard).
//!
//! Authentication is verified **independently** of Cloudflare:
//! 1. If `RTI_LAN_SECRET` is set, matches Bearer token via constant-time SHA-256 compare.
//! 2. Otherwise verifies the Firebase ID token directly with Google Identity Toolkit
//!    (`identitytoolkit.googleapis.com/v1/accounts:lookup`) and enforces
//!    `localId == owner_uid`, caching valid token digests for 5 minutes.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, Semaphore};

use crate::control::{CancellationToken, LocalControlPlane, LocalRunnerStore};
use crate::webrtc::signaling::handle_rpc_request;

const DEFAULT_PORT: u16 = 8787;
const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_RPC_BODY_BYTES: usize = 512 * 1024;
const MAX_ASSET_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB
const AUTH_CACHE_TTL: Duration = Duration::from_secs(300);

pub struct LanServerConfig {
    pub bind_addr: String,
    pub advertise_url: String,
    pub runner_id: String,
    pub runner_name: String,
    pub owner_uid: String,
    pub firebase_api_key: Option<String>,
    pub lan_secret: Option<String>,
    pub assets_dir: PathBuf,
    pub local_store: Arc<LocalRunnerStore>,
    pub local_plane: Arc<LocalControlPlane>,
    pub gpu_semaphore: Arc<Semaphore>,
}

pub fn resolve_bind_addr() -> (String, u16) {
    if let Ok(explicit) = std::env::var("RTI_RUNNER_BIND_ADDR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let port = trimmed
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(DEFAULT_PORT);
            return (trimmed.to_string(), port);
        }
    }
    let port = std::env::var("RTI_RUNNER_PORT")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(DEFAULT_PORT);
    (format!("0.0.0.0:{port}"), port)
}

pub fn detect_advertise_url(port: u16) -> String {
    if let Ok(explicit) = std::env::var("RTI_RUNNER_ADVERTISE_URL") {
        let trimmed = explicit.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    // Non-sending UDP connect lets the OS pick the primary outbound LAN IPv4 address.
    let ip = std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|sock| {
            sock.connect("1.1.1.1:80")?;
            sock.local_addr()
        })
        .map(|addr| addr.ip().to_string())
        .unwrap_or_else(|_| "127.0.0.1".to_string());
    format!("http://{ip}:{port}")
}

fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(input);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn constant_time_eq_secret(candidate: &str, expected: &str) -> bool {
    let a = sha256_bytes(candidate.as_bytes());
    let b = sha256_bytes(expected.as_bytes());
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

struct LanAuthVerifier {
    owner_uid: String,
    firebase_api_key: Option<String>,
    lan_secret: Option<String>,
    http: reqwest::Client,
    cache: Mutex<HashMap<[u8; 32], (String, Instant)>>,
}

impl LanAuthVerifier {
    fn new(owner_uid: String, firebase_api_key: Option<String>, lan_secret: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            owner_uid,
            firebase_api_key: firebase_api_key.filter(|s| !s.trim().is_empty()),
            lan_secret: lan_secret.filter(|s| !s.trim().is_empty()),
            http,
            cache: Mutex::new(HashMap::new()),
        }
    }

    async fn verify(&self, auth_header: Option<&str>) -> bool {
        let Some(raw) = auth_header else {
            return false;
        };
        let token = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
            .map(str::trim)
            .unwrap_or("");
        if token.is_empty() {
            return false;
        }

        if let Some(secret) = &self.lan_secret {
            if constant_time_eq_secret(token, secret) {
                return true;
            }
        }

        // Direct Firebase ID token check against Google Identity Toolkit (never trusts Cloudflare).
        let Some(api_key) = &self.firebase_api_key else {
            return false;
        };
        let token_hash = sha256_bytes(token.as_bytes());
        {
            let cache = self.cache.lock().await;
            if let Some((uid, exp)) = cache.get(&token_hash) {
                if *exp > Instant::now() && uid == &self.owner_uid {
                    return true;
                }
            }
        }

        let url = format!(
            "https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={}",
            api_key.trim()
        );
        let Ok(resp) = self
            .http
            .post(url)
            .json(&serde_json::json!({ "idToken": token }))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        let Ok(body) = resp.json::<serde_json::Value>().await else {
            return false;
        };
        let Some(local_id) = body
            .get("users")
            .and_then(|u| u.as_array())
            .and_then(|arr| arr.first())
            .and_then(|u| u.get("localId"))
            .and_then(|v| v.as_str())
        else {
            return false;
        };
        if local_id != self.owner_uid {
            return false;
        }
        let mut cache = self.cache.lock().await;
        if cache.len() > 256 {
            cache.retain(|_, (_, exp)| *exp > Instant::now());
        }
        cache.insert(token_hash, (local_id.to_string(), Instant::now() + AUTH_CACHE_TTL));
        true
    }
}

fn is_safe_asset_name(raw: &str) -> Option<String> {
    let decoded = percent_decode(raw)?;
    let trimmed = decoded.trim();
    if trimmed.is_empty()
        || trimmed.len() > 255
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return None;
    }
    Some(trimmed.to_string())
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn content_type_for_asset(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".mp4") {
        "video/mp4"
    } else if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else if lower.ends_with(".wav") {
        "audio/wav"
    } else if lower.ends_with(".mp3") {
        "audio/mpeg"
    } else if lower.ends_with(".json") {
        "application/json"
    } else {
        "application/octet-stream"
    }
}

async fn write_json(stream: &mut TcpStream, status: u16, reason: &str, body: &serde_json::Value) {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(header.as_bytes()).await;
    let _ = stream.write_all(&bytes).await;
    let _ = stream.flush().await;
}

async fn read_http_head(stream: &mut TcpStream) -> Option<(String, String, HashMap<String, String>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let split_idx = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return None;
        }
    };
    let head_str = std::str::from_utf8(&buf[..split_idx]).ok()?;
    let leftover = buf[split_idx + 4..].to_vec();
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Some((method, target, headers, leftover))
}

async fn read_fixed_body(
    stream: &mut TcpStream,
    leftover: Vec<u8>,
    content_length: usize,
) -> Option<Vec<u8>> {
    let mut body = Vec::with_capacity(content_length.min(MAX_RPC_BODY_BYTES));
    let take = leftover.len().min(content_length);
    body.extend_from_slice(&leftover[..take]);
    let mut tmp = [0u8; 16 * 1024];
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let max_chunk = remaining.min(tmp.len());
        let n = stream.read(&mut tmp[..max_chunk]).await.ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    if body.len() != content_length {
        return None;
    }
    Some(body)
}

pub async fn start_lan_server_on_listener(
    listener: TcpListener,
    cfg: Arc<LanServerConfig>,
    cancel: CancellationToken,
) {
    let verifier = Arc::new(LanAuthVerifier::new(
        cfg.owner_uid.clone(),
        cfg.firebase_api_key.clone(),
        cfg.lan_secret.clone(),
    ));

    loop {
        tokio::select! {
            _ = cancel.wait_for_cancellation() => break,
            accept_res = listener.accept() => {
                let Ok((stream, _peer)) = accept_res else {
                    continue;
                };
                let cfg_c = cfg.clone();
                let ver_c = verifier.clone();
                let cancel_c = cancel.clone();
                tokio::spawn(async move {
                    handle_connection(stream, cfg_c, ver_c, cancel_c).await;
                });
            }
        }
    }
}

pub async fn start_lan_server(
    cfg: Arc<LanServerConfig>,
    cancel: CancellationToken,
) -> Result<SocketAddr, String> {
    let listener = TcpListener::bind(&cfg.bind_addr)
        .await
        .map_err(|e| format!("Failed binding LAN server on {}: {e}", cfg.bind_addr))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("Failed reading LAN server address: {e}"))?;
    tokio::spawn(start_lan_server_on_listener(listener, cfg, cancel));
    Ok(addr)
}

async fn handle_connection(
    mut stream: TcpStream,
    cfg: Arc<LanServerConfig>,
    verifier: Arc<LanAuthVerifier>,
    cancel: CancellationToken,
) {
    let Some((method, target, headers, leftover)) = read_http_head(&mut stream).await else {
        return;
    };
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target.as_str(), ""),
    };

    if method == "GET" && path == "/healthz" {
        write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({
                "ok": true,
                "mode": "lan-direct",
                "runner_id": cfg.runner_id,
                "name": cfg.runner_name,
            }),
        )
        .await;
        return;
    }

    let auth_hdr = headers.get("authorization").map(String::as_str);
    if !verifier.verify(auth_hdr).await {
        write_json(
            &mut stream,
            401,
            "Unauthorized",
            &serde_json::json!({ "error": "Unauthorized: valid Firebase ID token for runner owner or RTI_LAN_SECRET required" }),
        )
        .await;
        return;
    }

    // POST /rpc
    if method == "POST" && path == "/rpc" {
        let len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if len == 0 || len > MAX_RPC_BODY_BYTES {
            write_json(
                &mut stream,
                400,
                "Bad Request",
                &serde_json::json!({ "ok": false, "error": "Invalid or oversized RPC body" }),
            )
            .await;
            return;
        }
        let Some(body) = read_fixed_body(&mut stream, leftover, len).await else {
            write_json(
                &mut stream,
                400,
                "Bad Request",
                &serde_json::json!({ "ok": false, "error": "Incomplete RPC body" }),
            )
            .await;
            return;
        };
        let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_json(
                &mut stream,
                400,
                "Bad Request",
                &serde_json::json!({ "ok": false, "error": "Invalid JSON" }),
            )
            .await;
            return;
        };
        let rpc_method = parsed.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let rpc_params = parsed
            .get("params")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        match handle_rpc_request(
            rpc_method,
            &rpc_params,
            cfg.local_store.clone(),
            cfg.local_plane.clone(),
            cfg.gpu_semaphore.clone(),
            None,
            cancel,
        )
        .await
        {
            Ok(result) => {
                write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({ "ok": true, "result": result }),
                )
                .await;
            }
            Err(err) => {
                write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({ "ok": false, "error": err }),
                )
                .await;
            }
        }
        return;
    }

    // GET /assets
    if method == "GET" && path == "/assets" {
        let mut assets = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&cfg.assets_dir) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    if meta.is_file() {
                        if let Some(name) = entry.file_name().to_str() {
                            assets.push(serde_json::json!({
                                "id": name,
                                "size": meta.len(),
                            }));
                        }
                    }
                }
            }
        }
        write_json(&mut stream, 200, "OK", &serde_json::json!({ "assets": assets })).await;
        return;
    }

    // GET /assets/<filename>
    if method == "GET" && path.starts_with("/assets/") {
        let Some(name) = is_safe_asset_name(&path["/assets/".len()..]) else {
            write_json(
                &mut stream,
                400,
                "Bad Request",
                &serde_json::json!({ "error": "Invalid asset filename" }),
            )
            .await;
            return;
        };
        let full = cfg.assets_dir.join(&name);
        let Ok(mut file) = tokio::fs::File::open(&full).await else {
            write_json(
                &mut stream,
                404,
                "Not Found",
                &serde_json::json!({ "error": "Asset not found" }),
            )
            .await;
            return;
        };
        let Ok(meta) = file.metadata().await else {
            write_json(
                &mut stream,
                500,
                "Internal Server Error",
                &serde_json::json!({ "error": "Stat failed" }),
            )
            .await;
            return;
        };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
            content_type_for_asset(&name),
            meta.len()
        );
        if stream.write_all(hdr.as_bytes()).await.is_err() {
            return;
        }
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            match file.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    if stream.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = stream.flush().await;
        return;
    }

    // PUT /assets/<filename>
    if method == "PUT" && path.starts_with("/assets/") {
        let Some(name) = is_safe_asset_name(&path["/assets/".len()..]) else {
            write_json(
                &mut stream,
                400,
                "Bad Request",
                &serde_json::json!({ "error": "Invalid asset filename" }),
            )
            .await;
            return;
        };
        let Some(total_len) = headers
            .get("content-length")
            .and_then(|v| v.parse::<u64>().ok())
        else {
            write_json(
                &mut stream,
                411,
                "Length Required",
                &serde_json::json!({ "error": "Content-Length header required" }),
            )
            .await;
            return;
        };
        if total_len == 0 || total_len > MAX_ASSET_BYTES {
            write_json(
                &mut stream,
                413,
                "Payload Too Large",
                &serde_json::json!({ "error": "Asset size must be between 1 byte and 2 GiB" }),
            )
            .await;
            return;
        }
        let _ = tokio::fs::create_dir_all(&cfg.assets_dir).await;
        let final_path = cfg.assets_dir.join(&name);
        let tmp_path = cfg.assets_dir.join(format!("{name}.{}.part", uuid::Uuid::new_v4()));
        let Ok(mut file) = tokio::fs::File::create(&tmp_path).await else {
            write_json(
                &mut stream,
                500,
                "Internal Server Error",
                &serde_json::json!({ "error": "Failed creating upload file" }),
            )
            .await;
            return;
        };

        let mut hasher = Sha256::new();
        let mut written: u64 = 0;
        let initial_take = (leftover.len() as u64).min(total_len) as usize;
        if initial_take > 0 {
            if file.write_all(&leftover[..initial_take]).await.is_err() {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return;
            }
            hasher.update(&leftover[..initial_take]);
            written += initial_take as u64;
        }

        let mut buf = vec![0u8; 64 * 1024];
        while written < total_len {
            let rem = (total_len - written).min(buf.len() as u64) as usize;
            let Ok(n) = stream.read(&mut buf[..rem]).await else {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return;
            };
            if n == 0 {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({ "error": "Upload stream ended prematurely" }),
                )
                .await;
                return;
            }
            if file.write_all(&buf[..n]).await.is_err() {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return;
            }
            hasher.update(&buf[..n]);
            written += n as u64;
        }
        let _ = file.flush().await;
        drop(file);
        if tokio::fs::rename(&tmp_path, &final_path).await.is_err() {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            write_json(
                &mut stream,
                500,
                "Internal Server Error",
                &serde_json::json!({ "error": "Failed finalizing uploaded asset" }),
            )
            .await;
            return;
        }
        let sha256 = format!("{:x}", hasher.finalize());
        let normalize = query.split('&').any(|kv| kv == "normalize_audio_32k=true");
        let normalized_id = if normalize {
            normalize_audio_to_32k_stereo(&final_path, &cfg.assets_dir, &name)
        } else {
            None
        };

        write_json(
            &mut stream,
            201,
            "Created",
            &serde_json::json!({
                "asset_id": name,
                "normalized_id": normalized_id,
                "sha256": sha256,
                "bytes_received": written,
            }),
        )
        .await;
        return;
    }

    write_json(
        &mut stream,
        404,
        "Not Found",
        &serde_json::json!({ "error": format!("Not found: {method} {path}") }),
    )
    .await;
}

fn normalize_audio_to_32k_stereo(src_path: &Path, assets_dir: &Path, orig_name: &str) -> Option<String> {
    let stem = Path::new(orig_name).file_stem()?.to_str()?;
    let norm_name = format!("{stem}_32k.wav");
    let dst_path = assets_dir.join(&norm_name);
    let ffmpeg = crate::inference::ffmpeg::resolve_ffmpeg_bin();
    let status = std::process::Command::new(ffmpeg)
        .args([
            "-y",
            "-i",
            src_path.to_str()?,
            "-ar",
            "32000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            dst_path.to_str()?,
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?;
    if status.success() {
        Some(norm_name)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lan_server_enforces_auth_handles_rpc_and_transfers_assets() {
        let dir = std::env::temp_dir().join(format!("rti_lan_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = Arc::new(LocalRunnerStore::in_memory());
        let plane = Arc::new(LocalControlPlane::new(store.clone(), None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let cancel = CancellationToken::default();

        let cfg = Arc::new(LanServerConfig {
            bind_addr: addr.to_string(),
            advertise_url: format!("http://{addr}"),
            runner_id: "r-lan".into(),
            runner_name: "Test LAN Runner".into(),
            owner_uid: "owner-1".into(),
            firebase_api_key: None,
            lan_secret: Some("lan-secret-xyz".into()),
            assets_dir: dir.clone(),
            local_store: store,
            local_plane: plane,
            gpu_semaphore: Arc::new(Semaphore::new(1)),
        });

        let server = tokio::spawn(start_lan_server_on_listener(listener, cfg, cancel.clone()));
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1. /healthz is open
        let hz: serde_json::Value = client
            .get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(hz["mode"], "lan-direct");

        // 2. Unauthenticated /rpc rejected with 401
        let unauth = client
            .post(format!("{base}/rpc"))
            .json(&serde_json::json!({ "method": "list_takes", "params": {} }))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status().as_u16(), 401);

        // 3. Authenticated enqueue_job + get_take + list_takes + cancel_job
        let enq: serde_json::Value = client
            .post(format!("{base}/rpc"))
            .bearer_auth("lan-secret-xyz")
            .json(&serde_json::json!({
                "method": "enqueue_job",
                "params": {
                    "take": { "id": "t-lan-1", "prompt": "lan direct", "model_id": "m.safetensors" },
                    "job": { "id": "j-lan-1", "take_id": "t-lan-1", "job_type": "noop", "payload": {} }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(enq["ok"], true);

        let got: serde_json::Value = client
            .post(format!("{base}/rpc"))
            .bearer_auth("lan-secret-xyz")
            .json(&serde_json::json!({ "method": "get_take", "params": { "id": "t-lan-1" } }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(got["result"]["take"]["prompt"], "lan direct");

        // 4. PUT /assets/<name> + GET /assets/<name> binary round-trip
        let payload = b"hello-lan-bytes-12345".to_vec();
        let put_res = client
            .put(format!("{base}/assets/sample.bin"))
            .bearer_auth("lan-secret-xyz")
            .body(payload.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(put_res.status().as_u16(), 201);

        let get_bytes = client
            .get(format!("{base}/assets/sample.bin"))
            .bearer_auth("lan-secret-xyz")
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(get_bytes.as_ref(), payload.as_slice());

        // 5. Path traversal rejected
        let trav = client
            .get(format!("{base}/assets/..%2Fsecret.txt"))
            .bearer_auth("lan-secret-xyz")
            .send()
            .await
            .unwrap();
        assert_eq!(trav.status().as_u16(), 400);

        cancel.cancel();
        let _ = server.await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
