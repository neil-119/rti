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

async function refreshAssets() {
  if (!invoke) return;
  const list = document.getElementById("assets-list");
  const loadingEl = document.getElementById("assets-loading");
  const emptyEl = document.getElementById("assets-empty");
  if (!list) return;

  try {
    const assets = await invoke("list_assets");
    if (loadingEl) loadingEl.style.display = "none";
    list.innerHTML = "";

    if (!assets || assets.length === 0) {
      if (emptyEl) emptyEl.style.display = "block";
      return;
    }
    if (emptyEl) emptyEl.style.display = "none";

    for (const asset of assets) {
      const li = document.createElement("li");
      li.className = "asset-item";

      const infoDiv = document.createElement("div");
      infoDiv.className = "asset-item-info";

      const titleSpan = document.createElement("span");
      titleSpan.className = "asset-item-title";
      titleSpan.textContent = (asset.mime_type?.startsWith("video") ? "🎬 " : "📦 ") + asset.id;

      const metaSpan = document.createElement("span");
      metaSpan.className = "asset-item-meta";
      metaSpan.textContent = formatBytes(asset.byte_length) + " · Modified: " + formatDate(asset.modified_at);

      infoDiv.appendChild(titleSpan);
      infoDiv.appendChild(metaSpan);

      const actionsDiv = document.createElement("div");
      actionsDiv.className = "asset-item-actions";

      if (asset.mime_type?.startsWith("video") || asset.id.endsWith(".mp4") || asset.id.endsWith(".webm") || asset.id.endsWith(".mov")) {
        const playBtn = document.createElement("button");
        playBtn.className = "asset-play-btn";
        playBtn.textContent = "▶ Preview";
        playBtn.onclick = () => playAsset(asset);
        actionsDiv.appendChild(playBtn);
      }

      const deleteBtn = document.createElement("button");
      deleteBtn.className = "asset-delete-btn";
      deleteBtn.textContent = "🗑️ Delete";
      deleteBtn.onclick = () => deleteAsset(asset.id);
      actionsDiv.appendChild(deleteBtn);

      li.appendChild(infoDiv);
      li.appendChild(actionsDiv);
      list.appendChild(li);
    }
  } catch (err) {
    console.error("Failed to list assets:", err);
  }
}

function playAsset(asset) {
  const card = document.getElementById("video-preview-card");
  const video = document.getElementById("preview-video-el");
  const title = document.getElementById("preview-title");
  if (!card || !video) return;

  const url = "http://127.0.0.1:13338/assets/" + encodeURIComponent(asset.id);
  title.textContent = "Preview: " + asset.id;
  video.src = url;
  card.style.display = "block";
  video.load();
  video.play().catch(() => {});
}

document.getElementById("close-preview-btn")?.addEventListener("click", () => {
  const card = document.getElementById("video-preview-card");
  const video = document.getElementById("preview-video-el");
  if (video) {
    video.pause();
    video.src = "";
  }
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

document.getElementById("import-asset-btn")?.addEventListener("click", async () => {
  try {
    const file = prompt("Enter full absolute path to the local media file to import:");
    if (!file) return;
    const res = await invoke("import_asset", { path: file.trim() });
    alert(`Imported "${res.id}" (${formatBytes(res.byte_length)}) into enclave.`);
    refreshAssets();
  } catch (err) {
    alert("Import failed: " + err);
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
