const invoke = window.__TAURI__?.core?.invoke || window.__TAURI__?.invoke || window.__TAURI__?.tauri?.invoke;

let currentWorkingDir = "";

function formatBytes(bytes) {
  if (!bytes || bytes === 0) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
}

function formatDate(epochSecs) {
  if (!epochSecs) return "Recently";
  return new Date(epochSecs * 1000).toLocaleString();
}

async function refresh() {
  const detail = document.getElementById("detail");
  if (!invoke) {
    if (detail) detail.textContent = "Open this UI through Tauri for live runner status.";
    return;
  }
  try {
    const value = await invoke("status");
    
    if (value.configuration_required) {
      document.getElementById("runner-container").style.display = "none";
      document.getElementById("login-container").style.display = "grid";
      document.getElementById("login-btn").style.display = "none";
      const errEl = document.getElementById("login-error");
      errEl.style.display = "block";
      errEl.style.color = "var(--text-muted)";
      errEl.textContent = "Configuration required: " + (value.detail ?? "Missing runner.toml");
      return;
    }

    if (!value.authenticated) {
      document.getElementById("login-container").style.display = "grid";
      document.getElementById("runner-container").style.display = "none";
      return;
    }

    document.getElementById("login-container").style.display = "none";
    document.getElementById("runner-container").style.display = "flex";
    
    document.getElementById("state").textContent = "online";
    document.getElementById("tenant").textContent = value.tenant_id ?? "-";
    document.getElementById("runner").textContent = value.runner_id ?? "-";
    document.getElementById("backend").textContent = value.backend_url ?? "-";
    if (detail) detail.textContent = "Runner is registered and polling control plane.";

    if (value.runner_name) {
      const nameInput = document.getElementById("runner-name");
      if (nameInput && document.activeElement !== nameInput) {
        nameInput.value = value.runner_name;
      }
    }
    
    await refreshWorkingDir();
    await refreshAssets();
  } catch (error) {
    if (detail) detail.textContent = "status error: " + String(error);
  }
}

async function refreshWorkingDir() {
  if (!invoke) return;
  try {
    const dir = await invoke("get_working_dir");
    currentWorkingDir = dir;
    const statusDirEl = document.getElementById("status-working-dir");
    if (statusDirEl) statusDirEl.textContent = dir;
    const assetsDirEl = document.getElementById("assets-working-dir-display");
    if (assetsDirEl) assetsDirEl.textContent = dir;
    const inputEl = document.getElementById("working-dir-input");
    if (inputEl && document.activeElement !== inputEl) {
      inputEl.value = dir;
    }
  } catch (err) {
    console.error("Failed to get working dir:", err);
  }
}

let cachedRunnerAssets = [];

function normalizeSearchText(text) {
  return (text || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

function intelligentMatch(target, query) {
  if (!query || !query.trim()) return true;
  if (!target) return false;

  const rawTarget = target.toLowerCase();
  const rawQuery = query.toLowerCase().trim();

  // 1. Direct raw substring
  if (rawTarget.includes(rawQuery)) return true;

  // 2. Normalized space/symbol separated match
  const normTarget = normalizeSearchText(target);
  const normQuery = normalizeSearchText(query);
  if (normTarget.includes(normQuery)) return true;

  // 3. Compact match (ignoring all symbols and spaces)
  const compactTarget = rawTarget.replace(/[^a-z0-9]/g, '');
  const compactQuery = rawQuery.replace(/[^a-z0-9]/g, '');
  if (compactTarget && compactQuery && compactTarget.includes(compactQuery)) return true;

  // 4. Token match: all query words exist in target
  const tokens = normQuery.split(/\s+/).filter(Boolean);
  if (tokens.length > 0 && tokens.every((tok) => normTarget.includes(tok) || compactTarget.includes(tok))) {
    return true;
  }

  // 5. Fuzzy character sequence in order
  if (compactQuery.length >= 2) {
    let qIdx = 0;
    for (let tIdx = 0; tIdx < compactTarget.length && qIdx < compactQuery.length; tIdx++) {
      if (compactTarget[tIdx] === compactQuery[qIdx]) {
        qIdx++;
      }
    }
    if (qIdx === compactQuery.length) return true;
  }

  return false;
}

function renderAssetList() {
  const list = document.getElementById("assets-list");
  const emptyEl = document.getElementById("assets-empty");
  const searchInput = document.getElementById("asset-search-input");
  if (!list) return;

  const query = searchInput ? searchInput.value.trim() : "";
  const filtered = cachedRunnerAssets.filter((a) => intelligentMatch(a.id, query));

  list.innerHTML = "";

  if (filtered.length === 0) {
    if (emptyEl) emptyEl.style.display = "block";
    return;
  }
  if (emptyEl) emptyEl.style.display = "none";

  for (const asset of filtered) {
    const li = document.createElement("li");
    li.className = "asset-item";

    const infoDiv = document.createElement("div");
    infoDiv.className = "asset-item-info";

    const mediaType = getMediaType(asset.id);
    const icon = mediaType === "image" ? "🖼️ " : mediaType === "audio" ? "🎵 " : "🎬 ";

    const titleSpan = document.createElement("span");
    titleSpan.className = "asset-item-title";
    titleSpan.textContent = icon + asset.id;

    const metaSpan = document.createElement("span");
    metaSpan.className = "asset-item-meta";
    metaSpan.textContent = formatBytes(asset.byte_length) + " · Modified: " + formatDate(asset.modified_at);

    infoDiv.appendChild(titleSpan);
    infoDiv.appendChild(metaSpan);

    const actionsDiv = document.createElement("div");
    actionsDiv.className = "asset-item-actions";

    const playBtn = document.createElement("button");
    playBtn.className = "asset-play-btn";
    playBtn.textContent = "▶ Preview";
    playBtn.onclick = () => playAsset(asset);
    actionsDiv.appendChild(playBtn);

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "asset-delete-btn";
    deleteBtn.textContent = "🗑️ Delete";
    deleteBtn.onclick = () => deleteAsset(asset.id);
    actionsDiv.appendChild(deleteBtn);

    li.appendChild(infoDiv);
    li.appendChild(actionsDiv);
    list.appendChild(li);
  }
}

document.getElementById("asset-search-input")?.addEventListener("input", () => {
  renderAssetList();
});

async function refreshAssets() {
  if (!invoke) return;
  const loadingEl = document.getElementById("assets-loading");

  try {
    const assets = await invoke("list_assets");
    if (loadingEl) loadingEl.style.display = "none";
    cachedRunnerAssets = assets || [];
    renderAssetList();
  } catch (err) {
    console.error("Failed to list assets:", err);
  }
}

function getMediaType(filename) {
  const lower = (filename || '').toLowerCase();
  if (['.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg', '.bmp', '.ico', '.tiff', '.tif', '.avif'].some(ext => lower.endsWith(ext))) {
    return 'image';
  }
  if (['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.flv', '.wmv', '.ts', '.3gp'].some(ext => lower.endsWith(ext))) {
    return 'video';
  }
  if (['.mp3', '.wav', '.ogg', '.flac', '.aac', '.m4a', '.wma', '.opus', '.mka'].some(ext => lower.endsWith(ext))) {
    return 'audio';
  }
  return 'other';
}

function playAsset(asset) {
  const card = document.getElementById("video-preview-card");
  const video = document.getElementById("preview-video-el");
  const audio = document.getElementById("preview-audio-el");
  const imgContainer = document.getElementById("preview-image-container");
  const img = document.getElementById("preview-image-el");
  const title = document.getElementById("preview-title");
  if (!card) return;

  const type = getMediaType(asset.id);
  const url = "http://127.0.0.1:13338/assets/" + encodeURIComponent(asset.id);
  title.textContent = (type === 'image' ? "🖼️ Image: " : type === 'audio' ? "🎵 Audio: " : "🎬 Video: ") + asset.id;

  if (video) { video.pause(); video.src = ""; video.style.display = "none"; }
  if (audio) { audio.pause(); audio.src = ""; audio.style.display = "none"; }
  if (imgContainer) { imgContainer.style.display = "none"; }
  if (img) { img.src = ""; }

  if (type === 'image') {
    if (img && imgContainer) {
      img.src = url;
      imgContainer.style.display = "block";
    }
  } else if (type === 'audio') {
    if (audio) {
      audio.src = url;
      audio.style.display = "block";
      audio.load();
      audio.play().catch(() => {});
    }
    if (video) {
      video.src = url;
      video.style.display = "block";
      video.load();
      video.play().catch(() => {});
    }
  }

  const pathContainer = document.getElementById("preview-path-container");
  const pathText = document.getElementById("preview-path-text");
  const copyBtn = document.getElementById("copy-preview-path-btn");
  if (pathText) {
    const fullPath = asset.path || ("[Working Directory]/" + asset.id);
    pathText.textContent = "📍 " + fullPath;
    if (copyBtn) {
      copyBtn.onclick = () => {
        if (navigator.clipboard) {
          navigator.clipboard.writeText(fullPath);
        }
        copyBtn.textContent = "✓ Copied!";
        setTimeout(() => (copyBtn.textContent = "📋 Copy Path"), 2000);
      };
    }
  }

  card.style.display = "block";
}

document.getElementById("close-preview-btn")?.addEventListener("click", () => {
  const card = document.getElementById("video-preview-card");
  const video = document.getElementById("preview-video-el");
  const audio = document.getElementById("preview-audio-el");
  const imgContainer = document.getElementById("preview-image-container");
  const img = document.getElementById("preview-image-el");
  if (video) {
    video.pause();
    video.src = "";
    video.style.display = "none";
  }
  if (audio) {
    audio.pause();
    audio.src = "";
    audio.style.display = "none";
  }
  if (imgContainer) imgContainer.style.display = "none";
  if (img) img.src = "";
  if (card) card.style.display = "none";
});

async function deleteAsset(id) {
  if (!confirm(`Are you sure you want to delete asset "${id}" from this runner's local enclave?`)) {
    return;
  }
  try {
    await invoke("delete_asset", { id });
    refreshAssets();
  } catch (err) {
    alert("Failed to delete asset: " + err);
  }
}

document.getElementById("login-btn")?.addEventListener("click", async () => {
  const errEl = document.getElementById("login-error");
  errEl.style.display = "block";
  errEl.style.color = "var(--text-muted)";
  errEl.textContent = "Waiting for browser login...";
  try {
    await invoke("login_via_browser");
    errEl.style.display = "none";
    refresh();
  } catch (err) {
    errEl.style.color = "var(--danger)";
    errEl.textContent = String(err);
  }
});

document.getElementById("logout-btn")?.addEventListener("click", async () => {
  try {
    await invoke("logout");
    refresh();
  } catch (err) {
    console.error(err);
  }
});

document.getElementById("settings-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("runner-name").value;
  try {
    await invoke("set_runner_name", { name });
    alert("Runner name saved!");
  } catch (err) {
    alert("Error saving runner name: " + err);
  }
});

// Working Directory Actions
document.getElementById("save-working-dir-btn")?.addEventListener("click", async () => {
  const input = document.getElementById("working-dir-input");
  const statusEl = document.getElementById("working-dir-status");
  if (!input) return;
  try {
    const updated = await invoke("set_working_dir", { path: input.value });
    statusEl.className = "field-status success";
    statusEl.textContent = "✓ Working directory updated: " + updated;
    refreshWorkingDir();
    refreshAssets();
  } catch (err) {
    statusEl.className = "field-status error";
    statusEl.textContent = "✕ Error: " + err;
  }
});

document.getElementById("reset-working-dir-btn")?.addEventListener("click", async () => {
  const statusEl = document.getElementById("working-dir-status");
  try {
    const def = await invoke("reset_working_dir");
    statusEl.className = "field-status success";
    statusEl.textContent = "✓ Reset to default directory: " + def;
    refreshWorkingDir();
    refreshAssets();
  } catch (err) {
    statusEl.className = "field-status error";
    statusEl.textContent = "✕ Error: " + err;
  }
});

const assetFileInput = document.getElementById("asset-file-input");

document.getElementById("import-asset-btn")?.addEventListener("click", () => {
  if (assetFileInput) {
    assetFileInput.value = "";
    assetFileInput.click();
  }
});

assetFileInput?.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  const allowedExts = [
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv", ".ts", ".3gp",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico", ".tiff", ".tif", ".avif",
    ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".wma", ".opus", ".mka"
  ];
  const isMedia = (file.type && (file.type.startsWith("image/") || file.type.startsWith("video/") || file.type.startsWith("audio/"))) ||
    allowedExts.some(ext => file.name.toLowerCase().endsWith(ext));

  if (!isMedia) {
    alert("Invalid file format. Only images, videos, and audio files are permitted.");
    e.target.value = "";
    return;
  }

  try {
    // If Tauri provides the path property on the File object, do fast zero-copy disk import
    if (file.path) {
      const res = await invoke("import_asset", { path: file.path });
      alert(`Imported "${res.id}" (${formatBytes(res.byte_length)}) into enclave.`);
    } else {
      // Read array buffer and write directly to enclave
      const buffer = await file.arrayBuffer();
      const bytes = Array.from(new Uint8Array(buffer));
      const res = await invoke("save_asset_bytes", { id: file.name, data: bytes });
      alert(`Imported "${res.id}" (${formatBytes(res.byte_length)}) into enclave.`);
    }
    refreshAssets();
  } catch (err) {
    alert("Import failed: " + err);
  } finally {
    e.target.value = "";
  }
});

document.getElementById("refresh-assets-btn")?.addEventListener("click", () => {
  refreshAssets();
});

document.getElementById("goto-settings-btn")?.addEventListener("click", () => {
  const settingsTab = document.querySelector('.tab[data-target="tab-settings"]');
  settingsTab?.click();
});

async function refreshLogs() {
  const logsOut = document.getElementById("logs-output");
  if (!logsOut) return;
  try {
    const logs = await invoke("get_logs");
    if (Array.isArray(logs)) {
      logsOut.textContent = logs.join("\n");
      logsOut.parentElement.scrollTop = logsOut.parentElement.scrollHeight;
    }
  } catch (err) {
    console.error("Failed to fetch logs:", err);
  }
}

// Tab switching
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
    tab.classList.add("active");
    const targetId = tab.getAttribute("data-target");
    const content = document.getElementById(targetId);
    if (content) content.classList.add("active");
    if (targetId === "tab-logs") {
      refreshLogs();
    } else if (targetId === "tab-assets") {
      refreshAssets();
    }
  });
});

window.addEventListener("load", () => {
  refresh();
  refreshLogs();
  setInterval(refreshLogs, 1500);
  setInterval(refresh, 3000);
});

const listen = window.__TAURI__?.core?.listen || window.__TAURI__?.event?.listen || window.__TAURI__?.listen;
if (listen) {
  listen("log_event", () => {
    refreshLogs();
  });
  listen("session_invalidated", () => {
    refresh();
  });
}
