async function refresh() {
  const detail = document.getElementById("detail");
  if (!window.__TAURI__?.core) {
    detail.textContent = "Open this UI through Tauri for live runner status.";
    return;
  }
  try {
    const value = await window.__TAURI__.core.invoke("status");
    document.getElementById("state").textContent = value.configuration_required
      ? "configuration required"
      : "authentication required";
    document.getElementById("tenant").textContent = value.tenant_id ?? "-";
    document.getElementById("runner").textContent = value.runner_id ?? "-";
    document.getElementById("backend").textContent = value.backend_url ?? "-";
    document.getElementById("policy").textContent = value.transport_policy;
    document.getElementById("download").textContent = value.model_download;
    detail.textContent = value.detail ?? "Firebase login values are placeholders; network is fail-closed.";
  } catch (error) {
    detail.textContent = `status error: ${String(error)}`;
  }
}

window.addEventListener("load", refresh);
