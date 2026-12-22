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

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// Toast Notification System
function showToast(message, type = "info", title = null) {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;

  const iconMap = {
    success: "✓",
    error: "✕",
    info: "ℹ"
  };
  const defaultTitleMap = {
    success: "Success",
    error: "Notice",
    info: "Information"
  };

  const iconEl = document.createElement("span");
  iconEl.className = "toast-icon";
  iconEl.textContent = iconMap[type] || "ℹ";

  const bodyEl = document.createElement("div");
  bodyEl.style.flex = "1";

  const titleEl = document.createElement("strong");
  titleEl.style.display = "block";
  titleEl.style.fontSize = "0.78rem";
  titleEl.style.fontWeight = "700";
  titleEl.style.marginBottom = "2px";
  titleEl.textContent = title || defaultTitleMap[type] || "RTI System";

  const msgEl = document.createElement("div");
  msgEl.style.fontSize = "0.82rem";
  msgEl.style.wordBreak = "break-word";
  msgEl.textContent = String(message);

  bodyEl.appendChild(titleEl);
  bodyEl.appendChild(msgEl);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.style.background = "none";
  closeBtn.style.border = "none";
  closeBtn.style.color = "#94a3b8";
  closeBtn.style.cursor = "pointer";
  closeBtn.style.padding = "2px 6px";
  closeBtn.style.fontSize = "0.9rem";
  closeBtn.textContent = "✕";
  closeBtn.onclick = () => {
    toast.classList.remove("show");
    setTimeout(() => toast.remove(), 250);
  };

  toast.appendChild(iconEl);
  toast.appendChild(bodyEl);
  toast.appendChild(closeBtn);
  container.appendChild(toast);

  // Trigger enter animation
  requestAnimationFrame(() => {
    toast.classList.add("show");
  });

  // Auto remove after 5 seconds
  setTimeout(() => {
    if (toast.parentElement) {
      toast.classList.remove("show");
      setTimeout(() => toast.remove(), 250);
    }
  }, 5000);
}

let mainWindowRevealed = false;

function revealMainWindowOnce() {
  if (mainWindowRevealed) return;
  mainWindowRevealed = true;
  if (!invoke) return;
  // Wait for two animation frames so the dark background is painted before showing.
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      invoke("show_main_window").catch(() => {});
    });
  });
}

function setBootHidden() {
  document.getElementById("boot-container")?.classList.add("hidden");
}

function showView(viewId, displayValue) {
  setBootHidden();
  const loginEl = document.getElementById("login-container");
  const runnerEl = document.getElementById("runner-container");
  if (viewId === "login-container") {
    runnerEl?.classList.add("hidden");
    if (runnerEl) runnerEl.style.display = "none";
    loginEl?.classList.remove("hidden");
    if (loginEl) loginEl.style.display = displayValue || "grid";
  } else {
    loginEl?.classList.add("hidden");
    if (loginEl) loginEl.style.display = "none";
    runnerEl?.classList.remove("hidden");
    if (runnerEl) runnerEl.style.display = displayValue || "flex";
  }
}

async function refresh() {
  const detail = document.getElementById("detail");
  if (!invoke) {
    showView("runner-container", "flex");
    if (detail) detail.textContent = "Open this UI through Tauri for live runner status.";
    revealMainWindowOnce();
    return;
  }
  try {
    const value = await invoke("status");
    
    if (value.configuration_required) {
      showView("login-container", "grid");
      document.getElementById("login-btn").style.display = "none";
      const errEl = document.getElementById("login-error");
      errEl.style.display = "block";
      errEl.style.color = "var(--text-muted)";
      errEl.textContent = "Configuration required: " + (value.detail ?? "Missing runner.toml");
      revealMainWindowOnce();
      return;
    }

    if (!value.authenticated) {
      showView("login-container", "grid");
      revealMainWindowOnce();
      return;
    }

    showView("runner-container", "flex");
    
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

    revealMainWindowOnce();

    // Load secondary panels concurrently without blocking initial reveal.
    Promise.allSettled([
      refreshWorkingDir(),
      refreshAssets(),
      refreshAutoUnload(),
    ]);
  } catch (error) {
    showView("runner-container", "flex");
    if (detail) detail.textContent = "status error: " + String(error);
    revealMainWindowOnce();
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
  title.textContent = (type === 'image' ? "🖼️ Image: " : type === 'audio' ? "🎵 Audio: " : "🎬 Video: ") + asset.id;

  if (video) { video.pause(); video.src = ""; video.style.display = "none"; }
  if (audio) { audio.pause(); audio.src = ""; audio.style.display = "none"; }
  if (imgContainer) { imgContainer.style.display = "none"; }
  if (img) { img.src = ""; }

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
    showToast(`Asset "${id}" deleted from local enclave.`, "success", "Asset Deleted");
    refreshAssets();
  } catch (err) {
    showToast("Failed to delete asset: " + err, "error", "Delete Failed");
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

async function refreshAutoUnload() {
  if (!invoke) return;
  try {
    const enabled = await invoke("get_auto_unload_models");
    const toggleEl = document.getElementById("auto-unload-models-toggle");
    if (toggleEl) {
      toggleEl.checked = !!enabled;
    }
  } catch (err) {
    console.error("Failed to get auto-unload state:", err);
  }
}

document.getElementById("settings-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("runner-name").value;
  const autoUnload = document.getElementById("auto-unload-models-toggle")?.checked ?? false;
  try {
    if (name) {
      await invoke("set_runner_name", { name });
    }
    await invoke("set_auto_unload_models", { enabled: autoUnload });
    showToast("Runner settings saved successfully!", "success", "Settings Saved");
  } catch (err) {
    showToast("Error saving runner settings: " + err, "error", "Settings Error");
  }
});

document.getElementById("auto-unload-models-toggle")?.addEventListener("change", async (e) => {
  try {
    await invoke("set_auto_unload_models", { enabled: e.target.checked });
  } catch (err) {
    console.error("Error updating auto-unload setting:", err);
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
    showToast("Invalid file format. Only images, videos, and audio files are permitted.", "error", "Import Error");
    e.target.value = "";
    return;
  }

  try {
    // If Tauri provides the path property on the File object, do fast zero-copy disk import
    if (file.path) {
      const res = await invoke("import_asset", { path: file.path });
      showToast(`Imported "${res.id}" (${formatBytes(res.byte_length)}) into enclave.`, "success", "Asset Imported");
    } else {
      // Read array buffer and write directly to enclave
      const buffer = await file.arrayBuffer();
      const bytes = Array.from(new Uint8Array(buffer));
      const res = await invoke("save_asset_bytes", { id: file.name, data: bytes });
      showToast(`Imported "${res.id}" (${formatBytes(res.byte_length)}) into enclave.`, "success", "Asset Imported");
    }
    refreshAssets();
  } catch (err) {
    showToast("Import failed: " + err, "error", "Import Failed");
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

// --- Hardware and Models Management ---
let cachedSpecs = null;
let cachedCatalog = null;
let activeModalityFilter = "recommended";

const MODEL_CATEGORY_META = {
  recommended: {
    title: "Studio Packs & Recommended",
    subtitle: "Pick a workflow pack — Voice-Cloned Cinema (LightX2V Ref2VA Turbo), Fast Cinema (pi-H3 1.5), Images, Audio, or 4K Restoration.",
    showHero: true,
  },
  video: {
    title: "Video Generation",
    subtitle: "Synchronized video + audio generation, MultiDiffusion, and 4K temporal upscaling models.",
    showHero: false,
  },
  image: {
    title: "Image Generation & Editing",
    subtitle: "Pure-Rust text-to-image and instruction-based single/multi-reference image editing models.",
    showHero: false,
  },
  tts: {
    title: "Text to Speech",
    subtitle: "Zero-shot voice cloning, paralinguistic prosody control, and 44.1 kHz speech synthesis.",
    showHero: false,
  },
  audio: {
    title: "Audio & Music",
    subtitle: "48 kHz stereo music composition, cinematic film scoring, and audio transcription models.",
    showHero: false,
  },
  all: {
    title: "All Safetensors Models",
    subtitle: "Complete catalog of hardware-calibrated pure-Rust models across every modality.",
    showHero: true,
  },
};

function matchesModelCategory(model, category) {
  const cat = (category || "all").toLowerCase();
  if (cat === "all") return true;
  if (cat === "recommended") return !!model.is_preferred;
  const modLower = (model.modality || "").toLowerCase();
  const idLower = (model.id || "").toLowerCase();
  if (cat === "video") return modLower.includes("video");
  if (cat === "image") return modLower.includes("image") || modLower.includes("vision");
  if (cat === "tts") {
    return modLower.includes("speech") || modLower.includes("tts") || idLower.includes("tts") || idLower.includes("ming");
  }
  if (cat === "audio") {
    if (modLower.includes("speech") || modLower.includes("tts") || idLower.includes("tts") || idLower.includes("ming")) {
      return false;
    }
    return modLower.includes("audio") || modLower.includes("music");
  }
  return modLower.includes(cat);
}

function updateSidebarModelCounts(models) {
  const categories = ["recommended", "video", "image", "tts", "audio", "all"];
  for (const cat of categories) {
    const el = document.getElementById(`nav-count-${cat}`);
    if (el) {
      el.textContent = String(models.filter(m => matchesModelCategory(m, cat)).length);
    }
  }
}

async function refreshHardware() {
  let specs = null;
  if (invoke) {
    try {
      specs = await invoke("get_system_info");
    } catch (e) {
      console.warn("Tauri invoke get_system_info failed:", e);
    }
  }

  if (specs) {
    cachedSpecs = specs;
    // Status tab elements
    const gpuEl = document.getElementById("hw-gpu");
    const vramEl = document.getElementById("hw-vram");
    const cpuEl = document.getElementById("hw-cpu");
    const coresEl = document.getElementById("hw-cores");
    const ramEl = document.getElementById("hw-ram");
    const diskEl = document.getElementById("hw-disk");

    // Models tab strip elements
    const modelsGpu = document.getElementById("models-gpu-label");
    const modelsVram = document.getElementById("models-vram-label");
    const modelsRam = document.getElementById("models-ram-label");
    const modelsDisk = document.getElementById("models-disk-label");
    const autoGpuEl = document.getElementById("auto-gpu-label");

    if (gpuEl) gpuEl.textContent = specs.gpu_name;
    if (vramEl) vramEl.textContent = specs.gpu_vram_formatted;
    if (cpuEl) cpuEl.textContent = specs.cpu_name;
    if (coresEl) coresEl.textContent = `${specs.cpu_cores} Cores available`;
    if (ramEl) ramEl.textContent = specs.ram_formatted;
    if (diskEl) diskEl.textContent = specs.disk_formatted;

    if (modelsGpu) modelsGpu.textContent = specs.gpu_name;
    if (modelsVram) modelsVram.textContent = specs.gpu_vram_formatted;
    if (modelsRam) modelsRam.textContent = specs.ram_formatted;
    if (modelsDisk) modelsDisk.textContent = specs.disk_formatted;
    if (autoGpuEl) autoGpuEl.textContent = `${specs.gpu_name} (${specs.gpu_vram_formatted})`;
  }
}

async function refreshModels() {
  let catalog = null;
  if (invoke) {
    try {
      catalog = await invoke("get_model_catalog");
    } catch (e) {
      console.warn("Tauri invoke get_model_catalog failed:", e);
    }
  }

  if (catalog) {
    cachedCatalog = catalog;
    renderModelCatalog(catalog);
  }
}

const STUDIO_PACKS = [
  {
    id: "voice-cinema",
    icon: "🎭",
    name: "Voice-Cloned Cinema",
    badge: "Voice Clone + Refs",
    badgeClass: "voice-pack",
    description: "Native <Audio 1> lip-synced voice cloning & multi-image (<Picture 1..9>) character/world consistency with LightX2V Ref2VA Turbo 4-Step (768p).",
    bestFor: "Dialogue scenes, recurring anime/film characters, voice cloning",
    category: "video",
    items: [
      { modelId: "minimax-h3-ref2va-turbo-4step", quantId: "lightx2v_ref2v_turbo_4step_bf16" },
      { modelId: "minimax-h3-ref2va-turbo-4step", quantId: "ref2va_pruned_int8_convrot" },
      { modelId: "minimax-h3-ref2va-turbo-4step", quantId: "qwen3vl_32b_minimax_h3_int8_convrot" },
      { modelId: "minimax-h3-ref2va-turbo-4step", quantId: "minimax_h3_video_vae_int8_convrot" },
      { modelId: "minimax-h3-ref2va-turbo-4step", quantId: "minimax_h3_audio_vae_fp32" }
    ]
  },
  {
    id: "fast-cinema",
    icon: "⚡",
    name: "Fast Cinema",
    badge: "Fastest Video",
    badgeClass: "fast-pack",
    description: "Ultra-fast 2–4 step video+audio without voice cloning via Lakonik pi-H3 1.5 DWD. Skips the 36-layer Video VAE and supports 16–60s continuous MovieRoll takes.",
    bestFor: "Rapid cuts, I2V/FL2V shots, long continuous scenes",
    category: "video",
    items: [
      { modelId: "minimax-h3-pi-4step-dwd", quantId: "pi_h3_4step_dwd_int8_convrot" },
      { modelId: "minimax-h3-pi-2step-dwd", quantId: "pi_h3_2step_dwd_int8_convrot" },
      { modelId: "minimax-h3-pi-4step-dwd", quantId: "fl2va_pruned_int8_convrot" },
      { modelId: "minimax-h3-pi-4step-dwd", quantId: "qwen3vl_32b_minimax_h3_int8_convrot" },
      { modelId: "minimax-h3-pi-4step-dwd", quantId: "minimax_h3_audio_vae_fp32" }
    ]
  },
  {
    id: "concept-lab",
    icon: "🎨",
    name: "Concept & Keyframe Lab",
    badge: "Images & Edits",
    badgeClass: "image-pack",
    description: "Native 4K text-to-image generation and multi-reference keyframe editing via SenseNova-U1.6-8B-MoT with fast 8-step LoRA.",
    bestFor: "Character sheets, scene keyframes, style locking before video",
    category: "image",
    items: [
      { modelId: "sensenova-u1.6-8b-mot", quantId: "sensenova_u16_int8_convrot" },
      { modelId: "sensenova-u1.6-8b-mot", quantId: "sensenova_u16_lora_8step" }
    ]
  },
  {
    id: "audio-studio",
    icon: "🎵",
    name: "Music & Voice Studio",
    badge: "Audio Only",
    badgeClass: "audio-pack",
    description: "Standalone audio production: 48 kHz stereo scores/songs up to 10 min (ACE Music V1 Flash) plus 44.1 kHz zero-shot voice cloning TTS (Ming 3.0).",
    bestFor: "Soundtracks, vocal tracks, narration & podcasts (no video GPU needed)",
    category: "audio",
    items: [
      { modelId: "ace-music-v1-flash", quantId: "acemusic_v1_flash_bf16" },
      { modelId: "ace-music-v1-flash", quantId: "acemusic_v1_flash_lm_bf16" },
      { modelId: "ace-music-v1-flash", quantId: "acemusic_v1_flash_decoder_f32" },
      { modelId: "ming-3.0-tts-0.5b", quantId: "ming_3_0_tts_0_5b_bf16" },
      { modelId: "ming-3.0-tts-0.5b", quantId: "ming_3_0_tts_campplus_safetensors" }
    ]
  },
  {
    id: "restoration-4k",
    icon: "✨",
    name: "4K Restoration Pack",
    badge: "Upscale",
    badgeClass: "upscale-pack",
    description: "1-step temporal video & image super-resolution using SeedVR2 3B NaDiT with wavelet color lock and causal VAE slicing.",
    bestFor: "Crisp 1080p/4K finishing passes without skin shimmer",
    category: "video",
    items: [
      { modelId: "seedvr2", quantId: "seedvr2_3b_int8_convrot" }
    ]
  },
  {
    id: "full-studio",
    icon: "★",
    name: "Complete Studio Stack",
    badge: "All-in-One",
    badgeClass: "full-pack",
    description: "Auto-calibrated bundle pairing video, image gen/editing, music, and TTS tuned automatically to your detected GPU VRAM.",
    bestFor: "End-to-end AI filmmaking on one workstation or Spark",
    category: "recommended",
    autoBundle: true
  }
];

function resolvePackEntries(pack, models) {
  const seen = new Set();
  const resolved = [];
  for (const item of pack.items || []) {
    const model = (models || []).find(m => m.id === item.modelId);
    if (!model) continue;
    const quant = (model.quants || []).find(q => q.quant_id === item.quantId);
    if (!quant) continue;
    if (seen.has(quant.filename)) continue;
    seen.add(quant.filename);
    resolved.push({ modelId: model.id, modelName: model.name, quant });
  }
  return resolved;
}

async function installStudioPack(pack, btnEl) {
  if (pack.autoBundle) {
    await applyAutoMode("parallelism", { autoDownload: true });
    return;
  }
  const models = cachedCatalog?.models || [];
  const entries = resolvePackEntries(pack, models);
  const missing = entries.filter(e => !e.quant.is_downloaded);
  if (missing.length === 0) {
    showToast(`${pack.name} is already installed and ready!`, "success");
    return;
  }
  if (!invoke) {
    showToast("Tauri desktop context required for pack downloads.", "error", "Environment Error");
    return;
  }
  if (btnEl) btnEl.disabled = true;
  showToast(`Installing ${pack.name} (${missing.length} safetensors file${missing.length === 1 ? "" : "s"})...`, "info", "Pack Install Started");
  let succeeded = 0;
  for (let i = 0; i < missing.length; i++) {
    const e = missing[i];
    if (btnEl) {
      btnEl.innerHTML = `<div class="spinner" style="display:inline-block;width:12px;height:12px;margin-right:6px;"></div> ${i + 1}/${missing.length}: ${escapeHtml(e.quant.filename.slice(0, 22))}...`;
    }
    try {
      await invoke("download_model", { modelId: e.modelId, quantId: e.quant.quant_id });
      succeeded++;
    } catch (err) {
      showToast(`Failed downloading ${e.quant.filename}: ${err}`, "error");
    }
  }
  if (succeeded > 0) {
    showToast(`${pack.name}: downloaded ${succeeded}/${missing.length} file(s).`, succeeded === missing.length ? "success" : "info", "Pack Updated");
  }
  await refreshModels();
}

function renderStudioPacks(models) {
  const grid = document.getElementById("studio-packs-grid");
  if (!grid) return;
  grid.innerHTML = "";

  for (const pack of STUDIO_PACKS) {
    const card = document.createElement("div");
    card.className = `studio-pack-card${pack.autoBundle ? " is-featured" : ""}`;

    let statusHtml = `<span class="pack-status">Auto-Calibrated</span>`;
    let metaLine = "Tunes quantizations to your GPU VRAM";
    let btnLabel = "★ Setup Full Stack";
    let btnDisabled = false;
    let isReady = false;

    if (!pack.autoBundle) {
      const entries = resolvePackEntries(pack, models);
      const totalGb = entries.reduce((sum, e) => sum + (e.quant.size_gb || 0), 0);
      const doneEntries = entries.filter(e => e.quant.is_downloaded);
      const missingEntries = entries.filter(e => !e.quant.is_downloaded);
      const remainingGb = missingEntries.reduce((sum, e) => sum + (e.quant.size_gb || 0), 0);
      const anyIncompat = missingEntries.some(e => !e.quant.is_compatible);

      if (entries.length > 0 && missingEntries.length === 0) {
        isReady = true;
        statusHtml = `<span class="pack-status ready">✓ Ready</span>`;
        metaLine = `${totalGb.toFixed(1)} GB installed`;
        btnLabel = "✓ Installed";
        btnDisabled = true;
      } else if (doneEntries.length > 0) {
        statusHtml = `<span class="pack-status partial">${doneEntries.length}/${entries.length} Installed</span>`;
        metaLine = `${remainingGb.toFixed(1)} GB remaining (${totalGb.toFixed(1)} GB total)`;
        btnLabel = anyIncompat ? `Install (${remainingGb.toFixed(1)} GB · Check VRAM)` : `⬇ Finish Pack (${remainingGb.toFixed(1)} GB)`;
      } else {
        statusHtml = anyIncompat
          ? `<span class="pack-status warn">Check VRAM</span>`
          : `<span class="pack-status">${entries.length} files</span>`;
        metaLine = `${totalGb.toFixed(1)} GB total (.safetensors only)`;
        btnLabel = `⬇ Install Pack (${totalGb.toFixed(1)} GB)`;
      }
    }

    card.innerHTML = `
      <div class="pack-head">
        <div class="pack-title-row">
          <span class="pack-icon">${pack.icon}</span>
          <strong>${escapeHtml(pack.name)}</strong>
        </div>
        ${statusHtml}
      </div>
      <div class="pack-badge-row">
        <span class="pack-badge ${pack.badgeClass}">${escapeHtml(pack.badge)}</span>
      </div>
      <p class="pack-desc">${escapeHtml(pack.description)}</p>
      <div class="pack-bestfor"><span>Best for:</span> ${escapeHtml(pack.bestFor)}</div>
      <div class="pack-foot">
        <span class="pack-size">${escapeHtml(metaLine)}</span>
      </div>
    `;

    const actions = document.createElement("div");
    actions.className = "pack-actions";
    const installBtn = document.createElement("button");
    installBtn.type = "button";
    installBtn.className = isReady ? "btn-secondary btn-sm pack-install-btn is-ready" : (pack.autoBundle ? "submit btn-sm pack-install-btn" : "btn-family-install pack-install-btn");
    installBtn.textContent = btnLabel;
    installBtn.disabled = btnDisabled;
    installBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      installStudioPack(pack, installBtn);
    });
    actions.appendChild(installBtn);

    if (!pack.autoBundle) {
      const browseBtn = document.createElement("button");
      browseBtn.type = "button";
      browseBtn.className = "link-btn";
      browseBtn.textContent = "Browse";
      browseBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        document.querySelector(`.tab[data-model-category="${pack.category}"]`)?.click();
      });
      actions.appendChild(browseBtn);
    }

    card.appendChild(actions);
    grid.appendChild(card);
  }
}

function updateRecommendedPillarStatus(models) {
  renderStudioPacks(models);
}

function updateStatusQuickstartVisibility(models) {
  const card = document.getElementById("status-quickstart-card");
  if (!card) return;
  const anyInstalled = (models || []).some(m =>
    (m.quants || []).some(q => q.is_downloaded)
  );
  if (anyInstalled) {
    card.classList.add("hidden");
  } else {
    card.classList.remove("hidden");
  }
}

function renderModelCatalog(catalog) {
  const container = document.getElementById("models-list");
  if (!container) return;

  const poolCoordText = document.getElementById("pool-coordination-text");
  if (poolCoordText && catalog.pool_summary) {
    poolCoordText.textContent = catalog.pool_summary;
  }

  updateRecommendedPillarStatus(catalog.models || []);
  updateStatusQuickstartVisibility(catalog.models || []);
  updateSidebarModelCounts(catalog.models || []);

  const meta = MODEL_CATEGORY_META[activeModalityFilter] || MODEL_CATEGORY_META.all;
  const titleEl = document.getElementById("models-view-title");
  const subEl = document.getElementById("models-view-subtitle");
  const heroCard = document.getElementById("recommended-standard-card");
  if (titleEl) titleEl.textContent = meta.title;
  if (subEl) subEl.textContent = meta.subtitle;
  if (heroCard) heroCard.style.display = meta.showHero ? "block" : "none";

  container.innerHTML = "";

  const filteredModels = (catalog.models || []).filter(m => matchesModelCategory(m, activeModalityFilter));

  if (filteredModels.length === 0) {
    container.innerHTML = `<div class="assets-empty"><p>No models found in "${escapeHtml(meta.title)}".</p></div>`;
    return;
  }

  filteredModels.forEach(model => {
    const card = document.createElement("div");
    card.className = model.is_preferred ? "model-card recommended" : "model-card";

    // Modality class
    let modClass = "video";
    const modLower = (model.modality || "").toLowerCase();
    if (modLower.includes("speech") || modLower.includes("tts")) modClass = "tts";
    else if (modLower.includes("audio") || modLower.includes("music")) modClass = "audio";
    else if (modLower.includes("image")) modClass = "image";
    else if (modLower.includes("text")) modClass = "text";

    // Check if entire family (or all required components) is downloaded
    const requiredQuants = model.quants.filter(q => q.recommended_for !== "optional_companion");
    const allDownloaded = requiredQuants.length > 0 && requiredQuants.every(q => q.is_downloaded);
    const someDownloaded = model.quants.some(q => q.is_downloaded);

    const header = document.createElement("div");
    header.className = "model-header";
    const roleTag = model.id.startsWith("minimax-h3-ref2va-turbo")
      ? '<span class="pack-badge voice-pack">Voice Clone + Refs</span>'
      : model.id.startsWith("minimax-h3-pi-")
        ? '<span class="pack-badge fast-pack">Fastest Video (No Voice Clone)</span>'
        : "";
    header.innerHTML = `
      <div>
        <div class="model-title-group">
          <h3>${escapeHtml(model.name)}</h3>
          ${model.is_preferred ? '<span class="model-badge recommended">★ Recommended</span>' : ""}
          ${roleTag}
          <span class="model-badge ${modClass}">${escapeHtml(model.modality)}</span>
          ${allDownloaded ? '<span class="badge-compat">✓ Ready</span>' : someDownloaded ? '<span class="badge-partial">Partially Installed</span>' : ""}
        </div>
        <div class="model-author">
          Published by <strong>${escapeHtml(model.author)}</strong>
        </div>
      </div>
      <span class="model-quant-count">
        ${model.quants.length} Safetensors File${model.quants.length === 1 ? "" : "s"}
      </span>
    `;

    const desc = document.createElement("p");
    desc.className = "model-desc";
    desc.textContent = model.description;

    card.appendChild(header);
    card.appendChild(desc);

    // 1-Click Family Install Bar for multi-part models
    const supportedFamilies = [
      "minimax-h3-pi-4step-dwd",
      "minimax-h3-pi-2step-dwd",
      "minimax-h3-ref2va-turbo-4step",
      "minimax-h3-ref2va-turbo-8step",
      "ace-music-v1-flash",
      "ming-3.0-tts-0.5b",
      "ace-step-1.5",
      "seedvr2",
      "sensenova-u1.6-8b-mot",
      "minimax-h3",
      "minimax-h3-fastvideo",
      "wan-2.1",
      "ltx-video"
    ];
    if (supportedFamilies.includes(model.id)) {
      const familyBar = document.createElement("div");
      familyBar.className = model.is_preferred ? "family-install-bar recommended" : "family-install-bar";

      if (allDownloaded) {
        familyBar.innerHTML = `
          <div class="family-install-info">
            <span style="color: #34d399; font-weight: 700;">✓</span>
            <span>All required weights for <strong>${escapeHtml(model.name)}</strong> are installed and ready for inference.</span>
          </div>
        `;
      } else {
        const familyBtn = document.createElement("button");
        familyBtn.type = "button";
        familyBtn.className = "btn-family-install";
        familyBtn.textContent = model.is_preferred
          ? `★ Install Recommended Bundle`
          : `Install Complete Family`;
        familyBtn.onclick = () => installModelFamily(model.id, familyBtn);

        const bundleDesc = model.id === "minimax-h3-ref2va-turbo-4step"
          ? "Downloads LightX2V Ref2VA Turbo 4-Step v1.0 768p LoRA + shared Ref2VA base DiT, Qwen3-VL, Video VAE, and Audio VAE."
          : model.id === "minimax-h3-ref2va-turbo-8step"
            ? "Downloads LightX2V Ref2VA Turbo 8-Step v1.1 768p LoRA + shared Ref2VA base DiT, Qwen3-VL, Video VAE, and Audio VAE."
            : model.id === "minimax-h3-pi-4step-dwd"
              ? "Downloads pi-H3 1.5 4-Step DWD adapter + shared MiniMax-H3 base DiT, Qwen3-VL, and Audio/Video VAEs."
              : model.id === "minimax-h3-pi-2step-dwd"
                ? "Downloads pi-H3 1.5 2-Step DWD adapter + shared MiniMax-H3 base DiT, Qwen3-VL, and Audio/Video VAEs."
                : model.id === "ace-music-v1-flash"
                  ? "Downloads FlowText2Music DiT, Looped Qwen3.5-2B LM, and EAR_VAE2 48 kHz spectral decoder."
                  : model.id === "ming-3.0-tts-0.5b"
                    ? "Downloads Ming 3.0 TTS BF16 weights + CAM++ zero-shot voice cloning encoder."
                    : "Downloads calibrated weights and required companions for this GPU (skips already-cached files).";

        familyBar.innerHTML = `
          <div class="family-install-info">
            <div>
              <strong style="color: #fff; display: block;">${model.is_preferred ? "Recommended Standard Bundle" : "1-Click Complete Bundle"}</strong>
              <span>${bundleDesc}</span>
            </div>
          </div>
        `;
        familyBar.appendChild(familyBtn);
      }
      card.appendChild(familyBar);
    }

    // Quants Container
    const quantsContainer = document.createElement("div");
    quantsContainer.className = "quants-container";

    model.quants.forEach(q => {
      const row = document.createElement("div");
      row.className = "quant-row";

      const info = document.createElement("div");
      info.className = "quant-info";

      // Meta tags row
      const metaRow = document.createElement("div");
      metaRow.className = "quant-meta-row";

      const precisionEl = document.createElement("strong");
      precisionEl.style.color = "#fff";
      precisionEl.style.fontSize = "0.85rem";
      precisionEl.textContent = q.precision;
      metaRow.appendChild(precisionEl);

      const fnEl = document.createElement("span");
      fnEl.className = "quant-filename";
      fnEl.textContent = q.filename;
      fnEl.title = "Click to copy filename";
      fnEl.onclick = () => {
        navigator.clipboard?.writeText(q.filename);
        showToast(`Copied "${q.filename}" to clipboard`, "info");
      };
      metaRow.appendChild(fnEl);

      if (q.recommended_for === "preferred") {
        const tag = document.createElement("span");
        tag.className = "quant-tag preferred";
        tag.textContent = "★ Recommended";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "required_base") {
        const tag = document.createElement("span");
        tag.className = "quant-tag parallelism";
        tag.textContent = "Required Base";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "optional_companion") {
        const tag = document.createElement("span");
        tag.className = "quant-tag companion";
        tag.textContent = "Optional (FL2VA Only)";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "fast_draft") {
        const tag = document.createElement("span");
        tag.className = "quant-tag parallelism";
        tag.textContent = "8-Step FastH3";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "prototyping") {
        const tag = document.createElement("span");
        tag.className = "quant-tag parallelism";
        tag.textContent = "Fast Draft";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "parallelism") {
        const tag = document.createElement("span");
        tag.className = "quant-tag parallelism";
        tag.textContent = "Parallelism";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "quality") {
        const tag = document.createElement("span");
        tag.className = "quant-tag quality";
        tag.textContent = "Studio Quality";
        metaRow.appendChild(tag);
      } else if (q.recommended_for === "companion") {
        const tag = document.createElement("span");
        tag.className = "quant-tag companion";
        tag.textContent = "Companion";
        metaRow.appendChild(tag);
      }

      info.appendChild(metaRow);

      const specsEl = document.createElement("div");
      specsEl.className = "quant-specs";
      specsEl.innerHTML = `File Size: <strong>${q.size_gb.toFixed(1)} GB</strong> · Minimum Required VRAM: <strong>${q.min_vram_gb.toFixed(0)} GB</strong>`;
      info.appendChild(specsEl);

      // Actions Column
      const actions = document.createElement("div");
      actions.className = "quant-actions";

      // Compatibility Badge
      const badge = document.createElement("span");
      if (q.is_compatible) {
        badge.className = "badge-compat";
        badge.textContent = "✓ Compatible";
      } else {
        badge.className = "badge-incompat";
        badge.textContent = `Requires ${q.min_vram_gb.toFixed(0)} GB VRAM`;
      }
      actions.appendChild(badge);

      // Download Button
      const btn = document.createElement("button");
      btn.type = "button";
      if (q.is_downloaded) {
        btn.className = "btn-secondary btn-sm";
        btn.style = "background: rgba(16, 185, 129, 0.15); border-color: rgba(16, 185, 129, 0.4); color: #34d399; cursor: default; font-weight: 700;";
        btn.textContent = "✓ Downloaded";
        btn.disabled = true;
      } else if (!q.is_compatible) {
        btn.className = "btn-secondary btn-sm";
        btn.style = "opacity: 0.5; cursor: not-allowed;";
        btn.textContent = "Insufficient VRAM";
        btn.disabled = true;
      } else {
        btn.className = "submit btn-sm";
        btn.textContent = "⬇ Download Safetensors";
        btn.onclick = () => downloadModel(model.id, q.quant_id, btn);
      }
      actions.appendChild(btn);

      row.appendChild(info);
      row.appendChild(actions);
      quantsContainer.appendChild(row);
    });

    card.appendChild(quantsContainer);
    container.appendChild(card);
  });
}

async function downloadModel(modelId, quantId, buttonEl) {
  if (buttonEl) {
    buttonEl.disabled = true;
    buttonEl.innerHTML = `<div class="spinner" style="display:inline-block;width:12px;height:12px;margin-right:6px;"></div> Downloading...`;
  }
  showToast(`Downloading weights for ${modelId} (${quantId})... This may take a few moments.`, "info", "Download Started");
  try {
    if (invoke) {
      const res = await invoke("download_model", { modelId, quantId });
      if (buttonEl) {
        buttonEl.className = "btn-secondary btn-sm";
        buttonEl.style = "background: rgba(16, 185, 129, 0.15); border-color: rgba(16, 185, 129, 0.4); color: #34d399; cursor: default; font-weight: 700;";
        buttonEl.textContent = "✓ Downloaded";
      }
      showToast(res, "success", "Download Complete");
      await refreshModels();
    } else {
      showToast("Tauri desktop context required for model downloads.", "error", "Environment Error");
    }
  } catch (err) {
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.className = "submit btn-sm";
      buttonEl.textContent = "⬇ Download Safetensors";
    }
    showToast(String(err), "error", "Download Failed");
  }
}

async function installModelFamily(family, buttonEl) {
  if (buttonEl) {
    buttonEl.disabled = true;
    buttonEl.innerHTML = `<div class="spinner" style="display:inline-block;width:12px;height:12px;margin-right:6px;"></div> Installing Family...`;
  }
  showToast(`Initiating complete model family installation for "${family}"...`, "info", "Auto-Install Started");
  try {
    if (invoke) {
      const res = await invoke("install_model_family", { family });
      showToast(res, "success", "Family Installed");
      await refreshModels();
    } else {
      showToast("Tauri desktop context required for family downloads.", "error", "Environment Error");
    }
  } catch (err) {
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.innerHTML = `⚡ 1-Click Install Complete Family`;
    }
    showToast(String(err), "error", "Family Installation Failed");
  }
}

async function applyAutoMode(strategy, options = {}) {
  const autoDownload = Boolean(options && options.autoDownload);
  const resultBox = document.getElementById("auto-mode-result-box");
  const badge = document.getElementById("current-auto-mode-badge");
  if (!resultBox) return;

  resultBox.style.display = "block";
  resultBox.innerHTML = `
    <div style="display: flex; align-items: center; gap: 8px; color: #cbd5e1; padding: 12px; font-size: 0.85rem;">
      <div class="spinner" style="display: inline-block;"></div>
      <span>Analyzing hardware and compiling optimal safetensors recommendations...</span>
    </div>
  `;

  try {
    let rec = null;
    if (invoke) {
      rec = await invoke("get_auto_recommendations", { strategy });
    }
    if (!rec) {
      resultBox.innerHTML = `<span style="color: #94a3b8; font-size: 13px;">Auto-recommendations require desktop Tauri runtime connectivity.</span>`;
      return;
    }

    if (badge) {
      badge.textContent = `Active Profile: ${strategy === "quality" ? "Quality" : "Recommended"}`;
      badge.style.background = strategy === "quality" ? "rgba(245, 158, 11, 0.2)" : "rgba(56, 189, 248, 0.2)";
      badge.style.color = strategy === "quality" ? "#fbbf24" : "#38bdf8";
      badge.style.borderColor = strategy === "quality" ? "rgba(245, 158, 11, 0.4)" : "rgba(56, 189, 248, 0.4)";
    }

    const missingModels = rec.selected_models.filter(m => !m.is_downloaded);
    const allReady = missingModels.length === 0;

    let html = `
      <div style="padding: 16px; background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(143, 77, 255, 0.3); border-radius: 10px;">
        <div style="display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 8px; gap: 12px; flex-wrap: wrap;">
          <div>
            <strong style="color: #fff; font-size: 0.95rem; display: block;">✓ ${rec.title}</strong>
            <p style="margin: 4px 0 0 0; font-size: 0.8rem; color: #94a3b8; line-height: 1.45;">${rec.description}</p>
          </div>
          <span style="font-size: 0.78rem; color: #38bdf8; font-weight: 700; background: rgba(56, 189, 248, 0.12); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(56, 189, 248, 0.3);">
            Peak VRAM: ${rec.total_vram_required_gb} GB
          </span>
        </div>

        <div style="display: flex; flex-direction: column; gap: 6px; margin: 12px 0;">
    `;

    for (const m of rec.selected_models) {
      html += `
        <div style="display: flex; align-items: center; justify-content: space-between; padding: 8px 12px; background: #070a14; border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; font-size: 0.78rem;">
          <div style="display: flex; align-items: center; gap: 8px;">
            <strong style="color: #fff;">${m.model_name}</strong>
            <span style="font-family: monospace; color: #93c5fd; background: rgba(56, 189, 248, 0.1); padding: 1px 6px; border-radius: 4px;">${m.filename}</span>
          </div>
          <div style="display: flex; align-items: center; gap: 10px;">
            <span style="color: #94a3b8;">${m.size_gb.toFixed(1)} GB</span>
            ${m.is_downloaded ? '<span style="color: #34d399; font-weight: 700;">✓ Installed</span>' : '<span style="color: #f59e0b;">Pending Download</span>'}
          </div>
        </div>
      `;
    }

    html += `</div>`;

    if (allReady) {
      html += `
        <div style="padding: 8px 12px; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 6px; font-size: 0.8rem; color: #34d399; font-weight: 600;">
          ✓ All recommended weights for this profile are already downloaded and ready!
        </div>
      `;
    } else {
      html += `
        <div style="display: flex; align-items: center; justify-content: flex-end; margin-top: 12px;">
          <button type="button" id="btn-download-auto-bundle" class="submit btn-sm" style="font-weight: 700;">
            ⬇ Download Missing Profile Weights (${missingModels.length} models)
          </button>
        </div>
      `;
    }

    html += `</div>`;
    resultBox.innerHTML = html;

    if (!allReady) {
      const bundleBtn = document.getElementById("btn-download-auto-bundle");
      const startBundleDownload = async () => {
        if (bundleBtn) {
          bundleBtn.disabled = true;
          bundleBtn.innerHTML = `<div class="spinner" style="display:inline-block;width:12px;height:12px;margin-right:6px;"></div> Downloading bundle...`;
        }
        showToast(`Starting sequential download of ${missingModels.length} models...`, "info", "Bundle Download Started");

        for (let i = 0; i < missingModels.length; i++) {
          const m = missingModels[i];
          if (bundleBtn) {
            bundleBtn.innerHTML = `<div class="spinner" style="display:inline-block;width:12px;height:12px;margin-right:6px;"></div> Downloading ${i + 1}/${missingModels.length}: ${escapeHtml(m.model_name)}...`;
          }
          try {
            await invoke("download_model", { modelId: m.model_id, quantId: m.quant_id });
            showToast(`Downloaded ${m.model_name} (${m.filename})`, "success");
          } catch (err) {
            showToast(`Failed downloading ${m.model_name}: ${err}`, "error");
          }
        }
        await refreshModels();
        await applyAutoMode(strategy);
      };

      if (bundleBtn) {
        bundleBtn.onclick = startBundleDownload;
      }
      if (autoDownload) {
        await startBundleDownload();
      }
    }
  } catch (err) {
    resultBox.innerHTML = `<span style="color: #ef4444; font-size: 13px;">Error calculating auto mode: ${err}</span>`;
  }
}

// --- AI Client Integrations ---
let lastMcpUrl = "https://mcp.rti.ai/mcp";

async function refreshIntegrations() {
  const list = document.getElementById("integrations-list");
  if (!invoke || !list) return;
  try {
    const data = await invoke("get_ai_integrations");
    renderIntegrations(data);
  } catch (err) {
    list.innerHTML = `<div class="assets-empty"><p>Failed to inspect AI integrations: ${escapeHtml(String(err))}</p></div>`;
  }
}

function renderIntegrations(data) {
  const urlEl = document.getElementById("integrations-mcp-url");
  const list = document.getElementById("integrations-list");
  if (!list || !data) return;
  lastMcpUrl = data.mcp_url || lastMcpUrl;
  if (urlEl) urlEl.textContent = lastMcpUrl;

  list.innerHTML = "";
  for (const client of data.clients || []) {
    const card = document.createElement("div");
    card.className = "integration-card" + (client.installed ? " is-installed" : "");

    const head = document.createElement("div");
    head.className = "integration-head";
    const title = document.createElement("h3");
    title.textContent = client.name;
    head.appendChild(title);

    const badges = document.createElement("div");
    badges.className = "integration-badges";
    if (client.installed) {
      const b = document.createElement("span");
      b.className = "integration-status installed";
      b.textContent = "✓ Installed";
      badges.appendChild(b);
    } else if (client.detected) {
      const b = document.createElement("span");
      b.className = "integration-status detected";
      b.textContent = "Detected";
      badges.appendChild(b);
    } else {
      const b = document.createElement("span");
      b.className = "integration-status";
      b.textContent = "Not Found";
      badges.appendChild(b);
    }
    head.appendChild(badges);
    card.appendChild(head);

    const tagline = document.createElement("p");
    tagline.className = "integration-tagline";
    tagline.textContent = client.tagline;
    card.appendChild(tagline);

    const pathEl = document.createElement("div");
    pathEl.className = "integration-path mono";
    pathEl.textContent = client.config_path;
    pathEl.title = "Config file path";
    card.appendChild(pathEl);

    if (client.note) {
      const noteEl = document.createElement("p");
      noteEl.className = "integration-note";
      noteEl.textContent = client.note;
      card.appendChild(noteEl);
    }

    const actions = document.createElement("div");
    actions.className = "integration-actions";

    const installBtn = document.createElement("button");
    installBtn.type = "button";
    installBtn.className = client.installed ? "btn-secondary btn-sm" : "submit btn-sm";
    const urlMismatch = client.installed && client.configured_url && client.configured_url !== lastMcpUrl;
    installBtn.textContent = client.installed ? (urlMismatch ? "Update Endpoint" : "Reinstall") : "Install RTI MCP";
    installBtn.addEventListener("click", () => installIntegration(client.id, client.name, installBtn));
    actions.appendChild(installBtn);

    if (client.installed) {
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn-secondary btn-sm";
      removeBtn.textContent = "Remove";
      removeBtn.addEventListener("click", () => uninstallIntegration(client.id, client.name, removeBtn));
      actions.appendChild(removeBtn);
    }

    const copySnippetBtn = document.createElement("button");
    copySnippetBtn.type = "button";
    copySnippetBtn.className = "link-btn";
    copySnippetBtn.textContent = "Copy Config";
    copySnippetBtn.addEventListener("click", () => {
      navigator.clipboard?.writeText(client.manual_snippet);
      showToast(`Copied ${client.name} ${client.config_format.toUpperCase()} snippet`, "info");
    });
    actions.appendChild(copySnippetBtn);

    if (client.cli_hint) {
      const copyCliBtn = document.createElement("button");
      copyCliBtn.type = "button";
      copyCliBtn.className = "link-btn";
      copyCliBtn.textContent = "Copy CLI";
      copyCliBtn.addEventListener("click", () => {
        navigator.clipboard?.writeText(client.cli_hint);
        showToast(`Copied CLI command for ${client.name}`, "info");
      });
      actions.appendChild(copyCliBtn);
    }

    card.appendChild(actions);
    list.appendChild(card);
  }
}

async function installIntegration(clientId, clientName, btn) {
  if (!invoke) return;
  if (btn) btn.disabled = true;
  try {
    await invoke("install_ai_integration", { clientId });
    showToast(`Added RTI MCP to ${clientName}.`, "success", "Integration Installed");
    await refreshIntegrations();
  } catch (err) {
    if (btn) btn.disabled = false;
    showToast(String(err), "error", `Failed to configure ${clientName}`);
  }
}

async function uninstallIntegration(clientId, clientName, btn) {
  if (!invoke) return;
  if (btn) btn.disabled = true;
  try {
    await invoke("uninstall_ai_integration", { clientId });
    showToast(`Removed RTI MCP from ${clientName}.`, "info", "Integration Removed");
    await refreshIntegrations();
  } catch (err) {
    if (btn) btn.disabled = false;
    showToast(String(err), "error", `Failed to remove ${clientName}`);
  }
}

document.getElementById("copy-mcp-url-btn")?.addEventListener("click", () => {
  navigator.clipboard?.writeText(lastMcpUrl);
  showToast(`Copied "${lastMcpUrl}" to clipboard`, "info");
});

document.getElementById("refresh-integrations-btn")?.addEventListener("click", () => {
  refreshIntegrations();
});

// Status first-run quickstart CTA -> switch to Recommended tab & start auto-calibrated downloads
document.getElementById("btn-status-oneclick-install")?.addEventListener("click", () => {
  const navBtn = document.querySelector('.tab[data-target="tab-models"][data-model-category="recommended"]');
  navBtn?.click();
  applyAutoMode("parallelism", { autoDownload: true });
});

// Pillar chip shortcuts -> jump directly to that model category in sidebar
document.querySelectorAll(".pillar-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    const pillar = chip.getAttribute("data-pillar");
    const targetCategory =
      pillar === "pi-h3" ? "video" :
      pillar === "sensenova" ? "image" :
      pillar === "ace-music" ? "audio" : "tts";
    const navBtn = document.querySelector(`.tab[data-model-category="${targetCategory}"]`);
    navBtn?.click();
  });
});

document.getElementById("btn-auto-parallelism")?.addEventListener("click", () => {
  applyAutoMode("parallelism");
});

document.getElementById("btn-auto-quality")?.addEventListener("click", () => {
  applyAutoMode("quality");
});

document.getElementById("refresh-models-btn")?.addEventListener("click", () => {
  refreshModels();
});

// Sidebar tab & model-category switching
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
    } else if (targetId === "tab-integrations") {
      refreshIntegrations();
    } else if (targetId === "tab-assets") {
      refreshAssets();
    } else if (targetId === "tab-status") {
      refreshHardware();
    } else if (targetId === "tab-models") {
      const cat = tab.getAttribute("data-model-category");
      if (cat) activeModalityFilter = cat;
      refreshHardware();
      if (cachedCatalog) {
        renderModelCatalog(cachedCatalog);
      }
      refreshModels();
    }
  });
});

// Script sits at end of <body>, so DOM is ready immediately.
(function bootstrapRunnerUi() {
  // Show the dark boot spinner promptly if status IPC takes longer than 350ms.
  setTimeout(revealMainWindowOnce, 350);
  refresh();
  refreshHardware();
  refreshModels();
  refreshLogs();
  refreshIntegrations();
  setInterval(refreshLogs, 1500);
  setInterval(refresh, 3000);
})();

const listen = window.__TAURI__?.core?.listen || window.__TAURI__?.event?.listen || window.__TAURI__?.listen;
if (listen) {
  listen("log_event", () => {
    refreshLogs();
  });
  listen("session_invalidated", () => {
    refresh();
  });
}
