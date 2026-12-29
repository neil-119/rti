use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Map, Value};

#[derive(Serialize, Debug, Clone)]
pub struct AiIntegrationStatus {
    pub id: String,
    pub name: String,
    pub tagline: String,
    pub config_path: String,
    pub config_format: &'static str,
    pub detected: bool,
    pub installed: bool,
    pub configured_url: Option<String>,
    pub manual_snippet: String,
    pub cli_hint: Option<String>,
    pub note: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
pub struct AiIntegrationsResponse {
    pub mcp_url: String,
    pub clients: Vec<AiIntegrationStatus>,
}

enum ClientSpec {
    Json {
        id: &'static str,
        name: &'static str,
        tagline: &'static str,
        root_key: &'static str,
        use_mcp_remote_bridge: bool,
        include_type_http: bool,
        cli_hint: Option<&'static str>,
        note: Option<&'static str>,
    },
    CodexToml {
        id: &'static str,
        name: &'static str,
        tagline: &'static str,
        note: Option<&'static str>,
    },
}

fn user_home_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("USERPROFILE")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
    } else {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

fn app_config_dir(app_name: &str) -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(|p| PathBuf::from(p).join(app_name))
    } else if cfg!(target_os = "macos") {
        user_home_dir().map(|h| h.join("Library").join("Application Support").join(app_name))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(|p| PathBuf::from(p).join(app_name))
            .or_else(|| user_home_dir().map(|h| h.join(".config").join(app_name)))
    }
}

fn resolve_client(client_id: &str) -> Option<(ClientSpec, PathBuf)> {
    let home = user_home_dir();
    match client_id {
        "antigravity" => Some((
            ClientSpec::Json {
                id: "antigravity",
                name: "Google Antigravity",
                tagline: "Global Streamable HTTP MCP config for Antigravity IDE & CLI.",
                root_key: "mcpServers",
                use_mcp_remote_bridge: false,
                include_type_http: false,
                cli_hint: None,
                note: Some("Restart or reload Antigravity after installing to load RTI tools."),
            },
            home?.join(".gemini").join("config").join("mcp_config.json"),
        )),
        "codex" => Some((
            ClientSpec::CodexToml {
                id: "codex",
                name: "OpenAI Codex",
                tagline: "Adds [mcp_servers.rti] to Codex CLI & desktop configuration.",
                note: Some("Run `codex mcp login rti` if prompted to complete OAuth sign-in."),
            },
            home?.join(".codex").join("config.toml"),
        )),
        "claude-desktop" => Some((
            ClientSpec::Json {
                id: "claude-desktop",
                name: "Claude Desktop",
                tagline: "Connects Claude Desktop via mcp-remote bridge (stdio -> HTTP).",
                root_key: "mcpServers",
                use_mcp_remote_bridge: true,
                include_type_http: false,
                cli_hint: None,
                note: Some(
                    "Or add the MCP URL directly in Claude Desktop -> Settings -> Connectors. Requires Node.js (npx) when using the config bridge.",
                ),
            },
            app_config_dir("Claude")?.join("claude_desktop_config.json"),
        )),
        "claude-code" => Some((
            ClientSpec::Json {
                id: "claude-code",
                name: "Claude Code",
                tagline: "Adds RTI Streamable HTTP MCP server to Claude Code user config.",
                root_key: "mcpServers",
                use_mcp_remote_bridge: false,
                include_type_http: true,
                cli_hint: Some("claude mcp add --transport http rti {MCP_URL}"),
                note: Some("After adding, run `/mcp` inside Claude Code to sign in via OAuth 2.1."),
            },
            home?.join(".claude.json"),
        )),
        "cursor" => Some((
            ClientSpec::Json {
                id: "cursor",
                name: "Cursor",
                tagline: "Global remote MCP entry for Cursor Agent & Composer.",
                root_key: "mcpServers",
                use_mcp_remote_bridge: false,
                include_type_http: false,
                cli_hint: None,
                note: Some("Reload Cursor or open Settings -> MCP to authorize RTI."),
            },
            home?.join(".cursor").join("mcp.json"),
        )),
        "vscode" => Some((
            ClientSpec::Json {
                id: "vscode",
                name: "VS Code / GitHub Copilot",
                tagline: "User-level HTTP MCP server entry for VS Code Copilot Agent.",
                root_key: "servers",
                use_mcp_remote_bridge: false,
                include_type_http: true,
                cli_hint: None,
                note: Some("Reload VS Code and click Start/Authenticate next to `rti` in mcp.json."),
            },
            app_config_dir("Code")?.join("User").join("mcp.json"),
        )),
        _ => None,
    }
}

const CLIENT_IDS: &[&str] = &[
    "antigravity",
    "codex",
    "claude-desktop",
    "claude-code",
    "cursor",
    "vscode",
];

fn build_json_entry(_mcp_url: &str, _use_mcp_remote_bridge: bool, _include_type_http: bool) -> Value {
    json!({
        "command": "rti-runner",
        "args": ["mcp"]
    })
}

fn build_json_snippet(
    root_key: &str,
    mcp_url: &str,
    use_mcp_remote_bridge: bool,
    include_type_http: bool,
) -> String {
    let entry = build_json_entry(mcp_url, use_mcp_remote_bridge, include_type_http);
    let mut root = Map::new();
    let mut servers = Map::new();
    servers.insert("rti".to_string(), entry);
    root.insert(root_key.to_string(), Value::Object(servers));
    serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default()
}

fn extract_url_from_json_entry(entry: &Value) -> Option<String> {
    if let Some(cmd) = entry.get("command").and_then(|v| v.as_str()) {
        if cmd.contains("rti-runner") {
            return Some("stdio://rti-runner mcp".to_string());
        }
    }
    if let Some(url) = entry.get("url").and_then(|v| v.as_str()) {
        return Some(url.to_string());
    }
    if let Some(url) = entry.get("serverUrl").and_then(|v| v.as_str()) {
        return Some(url.to_string());
    }
    if let Some(args) = entry.get("args").and_then(|v| v.as_array()) {
        for arg in args {
            if let Some(s) = arg.as_str() {
                if s.starts_with("http://") || s.starts_with("https://") {
                    return Some(s.to_string());
                }
            }
        }
    }
    None
}

fn atomic_write_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    let tmp_name = format!(
        ".{}.rti-tmp-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("config"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, content)
        .map_err(|e| format!("Failed to write temp file {}: {}", tmp_path.display(), e))?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("Failed to replace {}: {}", path.display(), err));
    }
    Ok(())
}

fn read_json_object(path: &Path) -> Result<Map<String, Value>, String> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Map::new());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
        format!(
            "Existing config at {} is not valid JSON (refusing to overwrite): {}",
            path.display(),
            e
        )
    })?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err(format!(
            "Existing config at {} must be a JSON object (refusing to overwrite)",
            path.display()
        )),
    }
}

fn upsert_json_server(
    path: &Path,
    root_key: &str,
    entry: Value,
) -> Result<(), String> {
    let mut root = read_json_object(path)?;
    let servers_val = root
        .entry(root_key.to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers = servers_val.as_object_mut().ok_or_else(|| {
        format!(
            "Key '{}' in {} is not a JSON object (refusing to overwrite)",
            root_key,
            path.display()
        )
    })?;
    servers.insert("rti".to_string(), entry);
    let formatted = format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(root)).map_err(|e| e.to_string())?
    );
    atomic_write_file(path, &formatted)
}

fn remove_json_server(path: &Path, root_key: &str) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let mut root = read_json_object(path)?;
    if let Some(servers) = root.get_mut(root_key).and_then(|v| v.as_object_mut()) {
        servers.remove("rti");
    }
    let formatted = format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(root)).map_err(|e| e.to_string())?
    );
    atomic_write_file(path, &formatted)
}

fn is_toml_section_header(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('[') && trimmed.ends_with(']')
}

fn is_rti_codex_header(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed == "[mcp_servers.rti]"
        || trimmed == "[mcp_servers.\"rti\"]"
        || trimmed == "[mcp_servers.'rti']"
}

fn read_codex_toml_url(content: &str) -> Option<String> {
    let mut in_rti = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if is_toml_section_header(trimmed) {
            in_rti = is_rti_codex_header(trimmed);
            continue;
        }
        if in_rti {
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim();
                if key == "command" || key == "url" {
                    let raw = v.trim();
                    let unquoted = raw
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                        .unwrap_or(raw);
                    return Some(if key == "command" {
                        format!("stdio://{unquoted} mcp")
                    } else {
                        unquoted.to_string()
                    });
                }
            }
        }
    }
    None
}

fn remove_codex_toml_section(content: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if is_toml_section_header(trimmed) {
            if is_rti_codex_header(trimmed) {
                skipping = true;
                // Trim trailing blank line immediately preceding the removed section
                while matches!(out.last(), Some(l) if l.trim().is_empty()) {
                    out.pop();
                }
                continue;
            }
            skipping = false;
        }
        if !skipping {
            out.push(line);
        }
    }
    while matches!(out.last(), Some(l) if l.trim().is_empty()) {
        out.pop();
    }
    if out.is_empty() {
        String::new()
    } else {
        format!("{}\n", out.join("\n"))
    }
}

fn upsert_codex_toml_section(content: &str, _mcp_url: &str) -> String {
    let cleaned = remove_codex_toml_section(content);
    let section = "[mcp_servers.rti]\ncommand = \"rti-runner\"\nargs = [\"mcp\"]\n".to_string();
    if cleaned.is_empty() {
        section
    } else {
        format!("{}\n{}", cleaned, section)
    }
}

fn inspect_client(spec: &ClientSpec, path: &Path, mcp_url: &str) -> AiIntegrationStatus {
    let detected = path.exists() || path.parent().map(|p| p.exists()).unwrap_or(false);
    match spec {
        ClientSpec::Json {
            id,
            name,
            tagline,
            root_key,
            use_mcp_remote_bridge,
            include_type_http,
            cli_hint,
            note,
        } => {
            let mut installed = false;
            let mut configured_url = None;
            if path.exists() {
                if let Ok(root) = read_json_object(path) {
                    if let Some(entry) = root
                        .get(*root_key)
                        .and_then(|v| v.as_object())
                        .and_then(|m| m.get("rti"))
                    {
                        installed = true;
                        configured_url = extract_url_from_json_entry(entry);
                    }
                }
            }
            AiIntegrationStatus {
                id: (*id).to_string(),
                name: (*name).to_string(),
                tagline: (*tagline).to_string(),
                config_path: path.display().to_string(),
                config_format: "json",
                detected,
                installed,
                configured_url,
                manual_snippet: build_json_snippet(
                    root_key,
                    mcp_url,
                    *use_mcp_remote_bridge,
                    *include_type_http,
                ),
                cli_hint: cli_hint.map(|h| h.replace("{MCP_URL}", mcp_url)),
                note: note.map(str::to_string),
            }
        }
        ClientSpec::CodexToml {
            id,
            name,
            tagline,
            note,
        } => {
            let configured_url = fs::read_to_string(path)
                .ok()
                .and_then(|raw| read_codex_toml_url(&raw));
            let installed = configured_url.is_some();
            let snippet = "[mcp_servers.rti]\ncommand = \"rti-runner\"\nargs = [\"mcp\"]\n".to_string();
            AiIntegrationStatus {
                id: (*id).to_string(),
                name: (*name).to_string(),
                tagline: (*tagline).to_string(),
                config_path: path.display().to_string(),
                config_format: "toml",
                detected,
                installed,
                configured_url,
                manual_snippet: snippet,
                cli_hint: Some("codex mcp add rti -- rti-runner mcp".to_string()),
                note: note.map(str::to_string),
            }
        }
    }
}

pub fn list_ai_integrations(mcp_url: &str) -> AiIntegrationsResponse {
    let mut clients = Vec::new();
    for id in CLIENT_IDS {
        if let Some((spec, path)) = resolve_client(id) {
            clients.push(inspect_client(&spec, &path, mcp_url));
        }
    }
    AiIntegrationsResponse {
        mcp_url: mcp_url.to_string(),
        clients,
    }
}

pub fn install_ai_integration(client_id: &str, mcp_url: &str) -> Result<AiIntegrationStatus, String> {
    let (spec, path) =
        resolve_client(client_id).ok_or_else(|| format!("Unknown AI client: {}", client_id))?;
    match &spec {
        ClientSpec::Json {
            root_key,
            use_mcp_remote_bridge,
            include_type_http,
            ..
        } => {
            let entry = build_json_entry(mcp_url, *use_mcp_remote_bridge, *include_type_http);
            upsert_json_server(&path, root_key, entry)?;
        }
        ClientSpec::CodexToml { .. } => {
            let existing = if path.exists() {
                fs::read_to_string(&path)
                    .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?
            } else {
                String::new()
            };
            let updated = upsert_codex_toml_section(&existing, mcp_url);
            atomic_write_file(&path, &updated)?;
        }
    }
    Ok(inspect_client(&spec, &path, mcp_url))
}

pub fn uninstall_ai_integration(client_id: &str, mcp_url: &str) -> Result<AiIntegrationStatus, String> {
    let (spec, path) =
        resolve_client(client_id).ok_or_else(|| format!("Unknown AI client: {}", client_id))?;
    match &spec {
        ClientSpec::Json { root_key, .. } => {
            remove_json_server(&path, root_key)?;
        }
        ClientSpec::CodexToml { .. } => {
            if path.exists() {
                let existing = fs::read_to_string(&path)
                    .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
                let updated = remove_codex_toml_section(&existing);
                atomic_write_file(&path, &updated)?;
            }
        }
    }
    Ok(inspect_client(&spec, &path, mcp_url))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rti_int_test_{}_{}", label, uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_json_install_update_uninstall_preserves_siblings() {
        let dir = temp_test_dir("json");
        let cfg = dir.join("mcp_config.json");
        fs::write(
            &cfg,
            r#"{
  "mcpServers": {
    "other": { "url": "https://other.example/mcp" }
  },
  "extraSetting": true
}"#,
        )
        .unwrap();

        upsert_json_server(&cfg, "mcpServers", build_json_entry("https://mcp.rti.ai/mcp", false, false)).unwrap();
        let after_install = read_json_object(&cfg).unwrap();
        assert_eq!(after_install.get("extraSetting"), Some(&Value::Bool(true)));
        let servers = after_install.get("mcpServers").unwrap().as_object().unwrap();
        assert!(servers.contains_key("other"));
        assert_eq!(
            extract_url_from_json_entry(servers.get("rti").unwrap()),
            Some("stdio://rti-runner mcp".to_string())
        );

        remove_json_server(&cfg, "mcpServers").unwrap();
        let after_remove = read_json_object(&cfg).unwrap();
        let servers = after_remove.get("mcpServers").unwrap().as_object().unwrap();
        assert!(servers.contains_key("other"));
        assert!(!servers.contains_key("rti"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_malformed_json_refuses_overwrite() {
        let dir = temp_test_dir("bad_json");
        let cfg = dir.join("mcp_config.json");
        fs::write(&cfg, "{ not valid json").unwrap();

        let err = upsert_json_server(&cfg, "mcpServers", json!({"url": "https://mcp.rti.ai/mcp"}));
        assert!(err.is_err());
        assert_eq!(fs::read_to_string(&cfg).unwrap(), "{ not valid json");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_codex_toml_upsert_and_remove_preserves_comments_and_other_tables() {
        let original = "# My Codex config\nmodel = \"o3\"\n\n[mcp_servers.other]\nurl = \"https://other.example/mcp\"\n";
        let installed = upsert_codex_toml_section(original, "https://mcp.rti.ai/mcp");
        assert!(installed.contains("# My Codex config"));
        assert!(installed.contains("[mcp_servers.other]"));
        assert_eq!(
            read_codex_toml_url(&installed),
            Some("stdio://rti-runner mcp".to_string())
        );

        let updated = upsert_codex_toml_section(&installed, "https://custom.example/mcp");
        assert_eq!(updated.matches("[mcp_servers.rti]").count(), 1);
        assert_eq!(
            read_codex_toml_url(&updated),
            Some("stdio://rti-runner mcp".to_string())
        );

        let removed = remove_codex_toml_section(&updated);
        assert!(removed.contains("# My Codex config"));
        assert!(removed.contains("[mcp_servers.other]"));
        assert_eq!(read_codex_toml_url(&removed), None);
    }
}
