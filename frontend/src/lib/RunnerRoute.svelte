<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { resolve } from '$app/paths';
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { createRtiApiClient, type Runner, type RunnerStats } from './api/rti';

  let runners = $state<Runner[]>([]);
  let runnerStatsMap = $state<Record<string, RunnerStats>>({});
  let loading = $state(true);
  let error = $state('');
  let deletingId = $state<string | null>(null);
  let confirmRunner = $state<Runner | null>(null);
  let pollTimer: ReturnType<typeof setInterval> | null = null;

  const api = createRtiApiClient();

  async function loadRunners(isInitial = false) {
    if (isInitial && runners.length === 0) {
      loading = true;
    }
    error = '';
    try {
      const freshRunners = await api.listRunners();
      runners = freshRunners;
      for (const r of freshRunners) {
        try {
          const stats = await api.getRunnerStats(r.id);
          runnerStatsMap[r.id] = stats;
        } catch {
          // ignore optional stats error
        }
      }
    } catch (err) {
      if (isInitial) {
        error = err instanceof Error ? err.message : 'Failed to fetch runners';
      }
    } finally {
      loading = false;
    }
  }

  function promptDelete(runner: Runner) {
    confirmRunner = runner;
  }

  function cancelDelete() {
    confirmRunner = null;
  }

  async function executeDelete() {
    if (!confirmRunner) return;
    const id = confirmRunner.id;
    deletingId = id;
    try {
      await api.deleteRunner(id);
      confirmRunner = null;
      await loadRunners(true);
    } catch (err) {
      error = err instanceof Error ? err.message : 'Failed to delete runner';
    } finally {
      deletingId = null;
    }
  }

  onMount(async () => {
    await loadRunners(true);
    pollTimer = setInterval(() => {
      // Avoid interrupting active confirmation dialogs
      if (!confirmRunner && !deletingId) {
        void loadRunners(false);
      }
    }, 4000);
  });

  onDestroy(() => {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  });
</script>

<AppShell>
  <div class="header-section">
    <div>
      <p class="eyebrow">CONTROL PLANE</p>
      <h1>Registered Runners</h1>
      <p class="intro">
        Manage desktop execution runners connected to your tenant workspace. Deleting a runner immediately revokes its credentials and logs out the desktop application.
      </p>
    </div>
  </div>

  {#if error}
    <div class="error-banner">
      <strong>Error:</strong> {error}
    </div>
  {/if}

  <section class="runners-container">
    {#if loading && runners.length === 0}
      <div class="empty-state">
        <div class="spinner"></div>
        <p>Discovering registered runners...</p>
      </div>
    {:else if runners.length === 0}
      <div class="empty-state">
        <span class="empty-icon">🖥️</span>
        <h3>No Runners Found</h3>
        <p>No active runners registered for this tenant. Run the RTI desktop application to pair a machine.</p>
        <a class="button setup-btn" href={resolve('/docs/runners')}>Runner Setup Guide</a>
      </div>
    {:else}
      <div class="runners-grid">
        {#each runners as runner (runner.id)}
          {@const stats = runnerStatsMap[runner.id]}
          <div class="runner-card-box">
            <div class="card-header">
              <div class="title-row">
                <span class="status-dot {runner.status}"></span>
                <h3>{runner.name || 'Unnamed Runner'}</h3>
                <span class="status-badge {runner.status}">
                  {runner.status === 'active' ? '🟢 Online' : '⚪ Offline'}
                </span>
              </div>
              <span class="runner-id">{runner.id}</span>
            </div>

            <div class="card-body">
              <div class="info-item">
                <span class="label">Host Machine</span>
                <span class="value">{runner.name || 'Local Desktop'}</span>
              </div>
              <div class="info-item">
                <span class="label">Installed Models</span>
                <span class="value">{runner.inventory?.length || stats?.inventory_count || 0}</span>
              </div>
              <div class="info-item">
                <span class="label">Active Jobs</span>
                <span class="value">{stats?.active_jobs_count || 0}</span>
              </div>
              <div class="info-item">
                <span class="label">Last Seen</span>
                <span class="value">{runner.last_seen_at ? new Date(runner.last_seen_at).toLocaleTimeString() : 'Recently'}</span>
              </div>
            </div>

            <div class="card-actions">
              <button
                class="delete-btn"
                onclick={() => promptDelete(runner)}
                disabled={deletingId === runner.id}>
                {deletingId === runner.id ? 'Deleting...' : '🗑️ Delete Runner'}
              </button>
            </div>
          </div>
        {/each}
      </div>
    {/if}
  </section>

  <!-- WEBRTC P2P ARCHITECTURE & TROUBLESHOOTING GUIDE -->
  <div class="webrtc-troubleshoot-card">
    <div class="webrtc-card-header">
      <span class="webrtc-icon">🌐</span>
      <div>
        <h3>Direct Peer-to-Peer WebRTC Architecture</h3>
        <p>Direct media streaming with metadata-only cloud signaling and public STUN discovery</p>
      </div>
    </div>
    <div class="webrtc-card-body">
      <p>
        RTI streams video, audio, images, and model data <strong>directly peer-to-peer</strong> between your devices using WebRTC and public STUN servers. We deliberately do <strong>not</strong> route high-bandwidth media through expensive cloud TURN relays to keep RTI completely free for the entire community.
      </p>
      <div class="webrtc-tip-box">
        <strong>💡 Having trouble connecting to a runner?</strong>
        <p>
          Direct WebRTC P2P relies on successful ICE candidate gathering and NAT traversal over public STUN. If connection negotiation fails, inspect candidate gathering states in your browser's WebRTC internals (e.g. <code>chrome://webrtc-internals</code> or <code>about:webrtc</code>) and check host NAT/firewall diagnostics to verify reflexive candidate discovery. Once direct connectivity is established, media streams peer-to-peer with zero cloud relay.
        </p>
      </div>
    </div>
  </div>

  <!-- DELETE CONFIRMATION MODAL -->
  {#if confirmRunner}
    <div
      class="modal-backdrop"
      onclick={cancelDelete}
      onkeydown={(e) => e.key === 'Escape' && cancelDelete()}
      role="button"
      tabindex="0"
      aria-label="Close modal backdrop">
      <div
        class="modal-card"
        onclick={(e) => e.stopPropagation()}
        onkeydown={(e) => e.stopPropagation()}
        role="dialog"
        tabindex="-1"
        aria-modal="true">
        <h3>Delete Runner?</h3>
        <p>
          Are you sure you want to delete <strong>"{confirmRunner.name || confirmRunner.id}"</strong>?
        </p>
        <p class="modal-warning">
          ⚠️ The connected desktop runner application will be immediately logged out and its connection terminated.
        </p>
        <div class="modal-actions">
          <button type="button" class="button cancel-btn" onclick={cancelDelete}>Cancel</button>
          <button type="button" class="button confirm-delete-btn" onclick={executeDelete} disabled={deletingId !== null}>
            {deletingId ? 'Deleting...' : 'Yes, Delete Runner'}
          </button>
        </div>
      </div>
    </div>
  {/if}

  <section class="downloads">
    <h2>Model downloads</h2>
    <p>Placeholder links only. No model download is implemented and no model bytes are sent through the RTI cloud control plane.</p>
    <div class="download-list">
      <button type="button" class="disabled-link" disabled>Desktop Runner (Windows) - Coming soon</button>
      <button type="button" class="disabled-link" disabled>Desktop Runner (Mac) - Coming soon</button>
    </div>
  </section>

  <Footer />
</AppShell>

<style>
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; font-weight: 600; margin-bottom: 4px; }
  h1 { margin: 0 0 6px 0; font-size: clamp(1.8rem, 4vw, 2.6rem); font-weight: 700; color: #fff; }
  .intro { color: #bac5df; margin: 0; line-height: 1.5; font-size: 0.95rem; }

  .header-section {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-bottom: 24px;
    gap: 16px;
    flex-wrap: wrap;
  }

  .button {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 16px;
    border-radius: 8px;
    background: #3853a6;
    border: 1px solid #4a67c5;
    color: #fff;
    font-weight: 600;
    font-size: 0.88rem;
    cursor: pointer;
    text-decoration: none;
    transition: background 0.15s ease, transform 0.1s ease;
  }
  .button:hover:not(:disabled) { background: #4a67c5; transform: translateY(-1px); }
  .button:disabled { opacity: 0.5; cursor: not-allowed; }
  .refresh-btn { background: #1e2538; border-color: #313a52; color: #dce5ff; }
  .refresh-btn:hover:not(:disabled) { background: #2a344d; }

  .error-banner {
    background: rgba(220, 38, 38, 0.15);
    border: 1px solid #dc2626;
    color: #fca5a5;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 20px;
    font-size: 0.9rem;
  }

  .runners-container {
    margin-bottom: 32px;
  }

  .runners-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
    gap: 18px;
  }

  .runner-card-box {
    background: #111522;
    border: 1px solid #20273c;
    border-radius: 12px;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .card-header {
    display: flex;
    flex-direction: column;
    gap: 4px;
    border-bottom: 1px solid #1c2438;
    padding-bottom: 12px;
  }

  .title-row {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .title-row h3 {
    margin: 0;
    font-size: 1.15rem;
    color: #fff;
    flex: 1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .status-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .status-dot.active {
    background: #22c55e;
    box-shadow: 0 0 8px #22c55e;
  }
  .status-dot.idle {
    background: #64748b;
  }

  .status-badge {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 12px;
  }
  .status-badge.active { background: rgba(34, 197, 94, 0.15); color: #4ade80; }
  .status-badge.idle { background: #242c44; color: #94a3b8; }

  .runner-id {
    font-size: 0.75rem;
    color: #7987a8;
    font-family: monospace;
  }

  .card-body {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }

  .info-item {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .info-item .label {
    font-size: 0.72rem;
    color: #8da4d8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .info-item .value {
    font-size: 0.9rem;
    color: #dce5ff;
    font-weight: 500;
  }

  .card-actions {
    display: flex;
    justify-content: flex-end;
    border-top: 1px solid #1c2438;
    padding-top: 14px;
    margin-top: auto;
  }

  .delete-btn {
    background: transparent;
    border: 1px solid #dc2626;
    color: #f87171;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, color 0.15s ease;
  }
  .delete-btn:hover:not(:disabled) {
    background: #dc2626;
    color: #fff;
  }
  .delete-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .empty-state {
    padding: 60px 20px;
    text-align: center;
    background: #111522;
    border: 1px dashed #28324e;
    border-radius: 12px;
    color: #8da4d8;
  }
  .empty-icon { font-size: 2.5rem; display: block; margin-bottom: 12px; }
  .empty-state h3 { color: #fff; margin: 0 0 6px 0; }
  .setup-btn { margin-top: 16px; }

  .spinner {
    width: 24px;
    height: 24px;
    border: 3px solid #242e47;
    border-top-color: #4a67c5;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 12px auto;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Modal Backdrop */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.75);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 1000;
    backdrop-filter: blur(4px);
  }
  .modal-card {
    background: #151a29;
    border: 1px solid #2b3045;
    border-radius: 12px;
    padding: 24px;
    max-width: 440px;
    width: 90%;
    color: #fff;
  }
  .modal-card h3 { margin: 0 0 10px 0; font-size: 1.2rem; }
  .modal-warning {
    background: rgba(220, 38, 38, 0.15);
    border: 1px solid rgba(220, 38, 38, 0.4);
    color: #fca5a5;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 0.84rem;
    line-height: 1.4;
    margin: 12px 0 20px 0;
  }
  .modal-actions {
    display: flex;
    justify-content: flex-end;
    gap: 10px;
  }
  .cancel-btn { background: #1e2538; border-color: #313a52; color: #dce5ff; }
  .confirm-delete-btn { background: #dc2626; border-color: #ef4444; color: #fff; }
  .confirm-delete-btn:hover:not(:disabled) { background: #b91c1c; }

  .downloads {
    margin-top: 28px;
    padding: 24px;
    border: 1px solid #20273c;
    border-radius: 14px;
    background: #111522;
  }
  .downloads h2 { margin: 0 0 8px 0; font-size: 1.2rem; color: #fff; }
  .download-list { display: grid; gap: 10px; margin-top: 14px; }
  .disabled-link { text-align: left; border: 0; padding: 0; background: transparent; font: inherit; opacity: .6; color: #8da4d8; }

  .webrtc-troubleshoot-card {
    margin-top: 32px;
    padding: 24px;
    background: radial-gradient(100% 100% at 0% 0%, rgba(56, 189, 248, 0.08) 0%, rgba(15, 23, 42, 0.4) 100%), #0d1222;
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 16px;
  }
  .webrtc-card-header {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 16px;
  }
  .webrtc-icon {
    font-size: 28px;
  }
  .webrtc-card-header h3 {
    margin: 0 0 4px 0;
    font-size: 1.15rem;
    color: #f1f5f9;
  }
  .webrtc-card-header p {
    margin: 0;
    font-size: 0.85rem;
    color: #38bdf8;
    font-weight: 500;
  }
  .webrtc-card-body > p {
    margin: 0 0 16px 0;
    font-size: 0.92rem;
    line-height: 1.5;
    color: #94a3b8;
  }
  .webrtc-tip-box {
    padding: 14px 18px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 10px;
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.5;
  }
  .webrtc-tip-box strong {
    display: block;
    margin-bottom: 6px;
    color: #38bdf8;
  }
  .webrtc-tip-box p {
    margin: 0;
  }
</style>
