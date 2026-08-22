const invoke = window.__TAURI__?.core?.invoke || window.__TAURI__?.invoke || window.__TAURI__?.tauri?.invoke;

async function refresh() {
  const detail = document.getElementById("detail");
  if (!invoke) {
    detail.textContent = "Open this UI through Tauri for live runner status.";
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
    detail.textContent = "Runner is registered and polling control plane.";

    if (value.runner_name) {
      document.getElementById("runner-name").value = value.runner_name;
    }
    
    refreshAssets();
  } catch (error) {
    detail.textContent = "status error: " + String(error);
  }
}

async function refreshAssets() {
  try {
    const assets = await invoke("list_assets");
    const list = document.getElementById("assets-list");
    list.innerHTML = "";
    for (const asset of assets) {
      const li = document.createElement("li");
      li.textContent = asset.id + " (" + asset.byte_length + " bytes)";
      list.appendChild(li);
    }
  } catch (err) {
    console.error("Failed to list assets:", err);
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
    alert("Settings saved!");
  } catch (err) {
    alert("Error: " + err);
  }
});

document.getElementById("import-asset-btn")?.addEventListener("click", async () => {
  try {
    const file = prompt("Enter absolute path to file to import into enclave:");
    if (!file) return;
    await invoke("import_asset", { path: file });
    refreshAssets();
  } catch (err) {
    alert("Import failed: " + err);
  }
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
    document.getElementById(targetId).classList.add("active");
    if (targetId === "tab-logs") {
      refreshLogs();
    }
  });
});

window.addEventListener("load", () => {
  refresh();
  refreshLogs();
  setInterval(refreshLogs, 1500);
});

const listen = window.__TAURI__?.core?.listen || window.__TAURI__?.event?.listen || window.__TAURI__?.listen;
if (listen) {
  listen("log_event", (event) => {
    refreshLogs();
  });
}
