<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { resolve } from '$app/paths';
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  import { createRtiApiClient, type Runner, type RunnerStats, type RunnerQueueResponse } from './api/rti';

  let runners = $state<Runner[]>([]);
  let runnerStatsMap = $state<Record<string, RunnerStats>>({});
  let loading = $state(true);
  let error = $state('');
  let deletingId = $state<string | null>(null);
  let confirmRunner = $state<Runner | null>(null);
  let queueModalRunner = $state<Runner | null>(null);
  let queueData = $state<RunnerQueueResponse | null>(null);
  let queueLoading = $state(false);
  let queueError = $state('');
  let prioritizingJobId = $state<string | null>(null);
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let queuePollTimer: ReturnType<typeof setInterval> | null = null;

  const api = createRtiApiClient();

  async function openQueue(runner: Runner) {
    queueModalRunner = runner;
    queueData = null;
    queueError = '';
    await loadQueue(runner.id);
    if (queuePollTimer) clearInterval(queuePollTimer);
    queuePollTimer = setInterval(() => {
      if (queueModalRunner) {
        void loadQueue(queueModalRunner.id, false);
      }
    }, 3000);
  }

  function closeQueue() {
    queueModalRunner = null;
    queueData = null;
    if (queuePollTimer) {
      clearInterval(queuePollTimer);
      queuePollTimer = null;
    }
  }

  async function loadQueue(runnerId: string, showSpinner = true) {
    if (showSpinner) queueLoading = true;
    queueError = '';
    try {
      queueData = await api.getRunnerQueue(runnerId);
    } catch (err) {
      queueError = err instanceof Error ? err.message : 'Failed to fetch runner queue';
    } finally {
      if (showSpinner) queueLoading = false;
    }
  }

  async function toggleJobPriority(jobId: string, currentPriority: number) {
    if (!queueModalRunner) return;
    prioritizingJobId = jobId;
    const newPriority = currentPriority > 0 ? 0 : 1;
    try {
      await api.prioritizeJob(jobId, newPriority);
      await loadQueue(queueModalRunner.id, false);
    } catch (err) {
      queueError = err instanceof Error ? err.message : 'Failed to update job priority';
    } finally {
      prioritizingJobId = null;
    }
  }

  let updatingUnloadId = $state<string | null>(null);

  async function toggleAutoUnload(runner: Runner) {
    updatingUnloadId = runner.id;
    const nextState = !runner.auto_unload_models;
    try {
      await api.updateRunner(runner.id, { auto_unload_models: nextState });
      runner.auto_unload_models = nextState;
      if (queueModalRunner && queueModalRunner.id === runner.id) {
        queueModalRunner.auto_unload_models = nextState;
      }
      if (queueData) {
        queueData.auto_unload_models = nextState;
      }
    } catch (err) {
      error = err instanceof Error ? err.message : 'Failed to update runner auto-unload setting';
    } finally {
      updatingUnloadId = null;
    }
  }

  function formatWaitTime(secs: number): string {
    if (secs < 60) return `${secs}s`;
    const mins = Math.floor(secs / 60);
    const remainingSecs = secs % 60;
    if (mins >= 60) {
      const hours = Math.floor(mins / 60);
      const remainingMins = mins % 60;
      return `${hours}h ${remainingMins}m`;
    }
    return remainingSecs > 0 ? `${mins}m ${remainingSecs}s` : `${mins}m`;
  }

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
    if (queuePollTimer) {
      clearInterval(queuePollTimer);
      queuePollTimer = null;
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
              <div class="info-item">
                <span class="label">Auto-Unload</span>
                <button
                  type="button"
                  class="toggle-unload-pill {runner.auto_unload_models ? 'enabled' : 'disabled'}"
                  onclick={() => toggleAutoUnload(runner)}
                  disabled={updatingUnloadId === runner.id}
                  title="Automatically unload models when not in use">
                  {runner.auto_unload_models ? '⚡ Auto-Unload: ON' : '🔥 Keep Hot in VRAM'}
                </button>
              </div>
            </div>

            <div class="card-actions">
              <button
                class="view-queue-btn"
                onclick={() => openQueue(runner)}>
                📋 View Job Queue & Order
              </button>
              <button
                class="delete-btn"
                onclick={() => promptDelete(runner)}
                disabled={deletingId === runner.id}>
                {deletingId === runner.id ? 'Deleting...' : '🗑️ Delete'}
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

  <!-- RUNNER QUEUE MODAL -->
  {#if queueModalRunner}
    <div
      class="modal-backdrop"
      onclick={closeQueue}
      onkeydown={(e) => e.key === 'Escape' && closeQueue()}
      role="button"
      tabindex="0"
      aria-label="Close queue modal">
      <div
        class="modal-card queue-modal"
        onclick={(e) => e.stopPropagation()}
        onkeydown={(e) => {
          if (e.key === 'Escape') {
            closeQueue();
          } else {
            e.stopPropagation();
          }
        }}
        role="dialog"
        tabindex="-1"
        aria-modal="true">
        <div class="queue-modal-header">
          <div class="queue-title-row">
            <span class="status-dot {queueModalRunner.status}"></span>
            <h2>{queueModalRunner.name || 'Runner'} Queue & Execution Order</h2>
            <span class="capacity-tag">Capacity: {queueData?.capacity ?? 1} slot{(queueData?.capacity ?? 1) > 1 ? 's' : ''}</span>
          </div>
          <div class="queue-header-actions">
            <button
              type="button"
              class="refresh-queue-btn"
              onclick={() => loadQueue(queueModalRunner!.id)}
              disabled={queueLoading}>
              {queueLoading ? 'Refreshing...' : '🔄 Refresh'}
            </button>
            <button type="button" class="close-queue-btn" onclick={closeQueue}>✕</button>
          </div>
        </div>

        <div class="queue-meta-bar">
          <div class="meta-item">
            <span class="meta-label">RUNNER ID:</span>
            <span class="meta-value mono">{queueModalRunner.id}</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">WARM MODEL IN VRAM:</span>
            <span class="meta-value warm-badge">
              {queueData?.warm_model_id ? `🔥 ${queueData.warm_model_id}` : '⚪ None (Cold)'}
            </span>
          </div>
          <div class="meta-item">
            <span class="meta-label">AUTO-UNLOAD:</span>
            <button
              type="button"
              class="toggle-unload-pill {queueModalRunner.auto_unload_models ? 'enabled' : 'disabled'}"
              onclick={() => toggleAutoUnload(queueModalRunner!)}
              disabled={updatingUnloadId === queueModalRunner.id}
              style="margin-left: 6px; padding: 2px 8px; font-size: 11px;"
              title="Automatically unload models when not in use">
              {queueModalRunner.auto_unload_models ? '⚡ ON (Frees VRAM)' : '🔥 OFF (Keep Hot)'}
            </button>
          </div>
          <div class="meta-item">
            <span class="meta-label">DISPATCH POLICY:</span>
            <span class="meta-value">⚡ Prioritized (Guaranteed Next) → 🔥 Warm Starving (Anti-Thrashing) → ⏳ Cold Starving → Fresh</span>
          </div>
        </div>

        {#if queueError}
          <div class="error-banner">{queueError}</div>
        {/if}

        <div class="queue-content-scroll">
          <!-- ACTIVE IN-FLIGHT SECTION -->
          <div class="queue-section">
            <div class="section-title-row">
              <h3>Active In-Flight Leases ({queueData?.active_jobs?.length || 0})</h3>
              <span class="section-hint">Tasks currently executing on this runner's GPU/CPU slots</span>
            </div>

            {#if !queueData || queueData.active_jobs.length === 0}
              <div class="empty-queue-slot">
                <p>No active leases executing right now. Runner execution slot is idle.</p>
              </div>
            {:else}
              <div class="jobs-list">
                {#each queueData.active_jobs as job (job.id)}
                  <div class="job-card active-job-card">
                    <div class="job-card-header">
                      <span class="job-status-pill in-progress">🟢 RUNNING</span>
                      <span class="job-model-badge">{job.model_id || 'Direct Ingest'}</span>
                      <span class="job-id-mono">{job.id}</span>
                      {#if job.lease_expires_at}
                        <span class="lease-countdown">Expires: {new Date(job.lease_expires_at).toLocaleTimeString()}</span>
                      {/if}
                    </div>
                    <div class="job-card-details">
                      <span>Attempts: {job.attempts}</span>
                      <span>Running for: {formatWaitTime(job.age_secs)}</span>
                      <span>Type: {job.job_type}</span>
                    </div>

                    <div class="job-progress-container">
                      <div class="job-progress-header">
                        <span class="progress-title">
                          {job.stage || 'Inference'}
                          {#if job.step && job.total_steps}
                            · Step {job.step}/{job.total_steps}
                          {/if}
                          {#if job.chunk && job.total_chunks && job.total_chunks > 1}
                            (Chunk {job.chunk}/{job.total_chunks})
                          {/if}
                        </span>
                        <span class="progress-badge">{job.progress ?? 0}%</span>
                      </div>
                      <div class="progress-track">
                        <div
                          class="progress-bar-fill"
                          style="width: {job.progress ?? 0}%;"
                        ></div>
                      </div>
                    </div>
                  </div>
                {/each}
              </div>
            {/if}
          </div>

          <!-- UPCOMING QUEUE IN AUTHORITATIVE ORDER -->
          <div class="queue-section">
            <div class="section-title-row">
              <h3>Upcoming Queued Jobs ({queueData?.queued_jobs?.length || 0})</h3>
              <span class="section-hint">Ordered by authoritative dispatch sequence (Rank #1 runs next)</span>
            </div>

            {#if !queueData || queueData.queued_jobs.length === 0}
              <div class="empty-queue-slot">
                <p>Queue is clear! No pending tasks waiting for this runner.</p>
              </div>
            {:else}
              <div class="jobs-list">
                {#each queueData.queued_jobs as job, idx (job.id)}
                  <div class="job-card queued-job-card {job.is_prioritized ? 'is-prioritized' : ''}">
                    <div class="rank-column">
                      <span class="rank-number {idx === 0 ? 'rank-next' : ''}">
                        #{job.queue_rank || idx + 1}
                      </span>
                      {#if idx === 0}
                        <span class="next-pill">NEXT</span>
                      {/if}
                    </div>

                    <div class="job-main-info">
                      <div class="job-badge-row">
                        <span class="job-model-badge {job.is_warm ? 'model-warm' : 'model-cold'}">
                          {job.is_warm ? '🔥' : '❄️'} {job.model_id || 'take.ingest'}
                        </span>

                        {#if job.is_prioritized}
                          <span class="queue-badge prio-badge">⚡ Prioritized (Guaranteed Next)</span>
                        {/if}

                        {#if job.is_starving}
                          <span class="queue-badge starve-badge">⏳ Starving ({formatWaitTime(job.age_secs)})</span>
                        {/if}

                        {#if job.is_warm}
                          <span class="queue-badge warm-badge-tag">Warm Match (No Reload)</span>
                        {/if}
                      </div>

                      <div class="job-meta-row">
                        <span class="job-id-mono">{job.id}</span>
                        <span>Waited: {formatWaitTime(job.age_secs)}</span>
                        <span>Attempts: {job.attempts}</span>
                        <span>Created: {new Date(job.created_at).toLocaleTimeString()}</span>
                      </div>
                    </div>

                    <div class="job-action-column">
                      <button
                        type="button"
                        class="prio-toggle-btn {job.is_prioritized ? 'prio-active' : ''}"
                        onclick={() => toggleJobPriority(job.id, job.priority)}
                        disabled={prioritizingJobId === job.id}
                        title={job.is_prioritized ? 'Remove priority' : 'Prioritize: guarantee this runs next'}>
                        {#if prioritizingJobId === job.id}
                          <span>Updating...</span>
                        {:else if job.is_prioritized}
                          <span>⚪ Deprioritize</span>
                        {:else}
                          <span>⚡ Prioritize</span>
                        {/if}
                      </button>
                    </div>
                  </div>
                {/each}
              </div>
            {/if}
          </div>
        </div>
      </div>
    </div>
  {/if}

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
  .toggle-unload-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
    transition: all 0.15s ease;
  }
  .toggle-unload-pill.enabled {
    background: rgba(56, 189, 248, 0.15);
    border-color: #38bdf8;
    color: #7dd3fc;
  }
  .toggle-unload-pill.enabled:hover {
    background: rgba(56, 189, 248, 0.25);
  }
  .toggle-unload-pill.disabled {
    background: rgba(249, 115, 22, 0.15);
    border-color: #f97316;
    color: #fdba74;
  }
  .toggle-unload-pill.disabled:hover {
    background: rgba(249, 115, 22, 0.25);
  }
  .toggle-unload-pill:disabled {
    opacity: 0.6;
    cursor: wait;
  }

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

  /* View Queue Button */
  .view-queue-btn {
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #a5b4fc;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    margin-right: 8px;
    transition: all 0.15s ease;
  }
  .view-queue-btn:hover {
    background: #4f46e5;
    border-color: #6366f1;
    color: #fff;
  }

  /* Queue Modal Styling */
  .modal-card.queue-modal {
    max-width: 860px;
    width: 95%;
    max-height: 88vh;
    display: flex;
    flex-direction: column;
    padding: 24px;
    background: #0f1523;
    border: 1px solid #28334e;
    box-shadow: 0 25px 60px -15px rgba(0, 0, 0, 0.7);
  }
  .queue-modal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #1f283e;
    padding-bottom: 14px;
    margin-bottom: 14px;
  }
  .queue-title-row {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .queue-title-row h2 {
    margin: 0;
    font-size: 1.25rem;
    color: #fff;
  }
  .capacity-tag {
    background: rgba(148, 163, 184, 0.12);
    color: #94a3b8;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 500;
  }
  .queue-header-actions {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .refresh-queue-btn {
    background: #1e263c;
    border: 1px solid #334063;
    color: #cbd5e1;
    padding: 5px 12px;
    border-radius: 6px;
    font-size: 0.8rem;
    cursor: pointer;
    transition: background 0.15s;
  }
  .refresh-queue-btn:hover:not(:disabled) {
    background: #2b3654;
    color: #fff;
  }
  .close-queue-btn {
    background: transparent;
    border: none;
    color: #94a3b8;
    font-size: 1.2rem;
    cursor: pointer;
    padding: 4px 8px;
    border-radius: 4px;
  }
  .close-queue-btn:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.1);
  }

  .queue-meta-bar {
    background: #141b2c;
    border: 1px solid #222d46;
    border-radius: 8px;
    padding: 10px 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 16px;
    font-size: 0.8rem;
  }
  .meta-item {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .meta-label {
    color: #64748b;
    font-weight: 600;
  }
  .meta-value {
    color: #cbd5e1;
  }
  .meta-value.mono {
    font-family: monospace;
    color: #93c5fd;
  }
  .meta-value.warm-badge {
    color: #f97316;
    font-weight: 600;
  }

  .queue-content-scroll {
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 20px;
    padding-right: 4px;
  }
  .queue-section {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .section-title-row {
    display: flex;
    align-items: baseline;
    gap: 10px;
    border-bottom: 1px solid #1a2236;
    padding-bottom: 6px;
  }
  .section-title-row h3 {
    margin: 0;
    font-size: 0.98rem;
    color: #f1f5f9;
  }
  .section-hint {
    font-size: 0.78rem;
    color: #64748b;
  }

  .empty-queue-slot {
    background: rgba(15, 23, 42, 0.4);
    border: 1px dashed #202b42;
    border-radius: 8px;
    padding: 20px;
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
  }
  .empty-queue-slot p {
    margin: 0;
  }

  .jobs-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .job-card {
    background: #141b2c;
    border: 1px solid #202a42;
    border-radius: 8px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    gap: 14px;
    transition: border-color 0.15s;
  }
  .job-card.active-job-card {
    border-left: 4px solid #22c55e;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 6px;
  }
  .job-card.queued-job-card {
    border-left: 4px solid #475569;
  }
  .job-card.queued-job-card.is-prioritized {
    border-left: 4px solid #f59e0b;
    border-color: rgba(245, 158, 11, 0.35);
    background: rgba(245, 158, 11, 0.04);
  }

  .job-card-header {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    flex-wrap: wrap;
  }
  .job-status-pill {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
  }
  .job-status-pill.in-progress {
    background: rgba(34, 197, 94, 0.15);
    color: #4ade80;
  }
  .lease-countdown {
    margin-left: auto;
    font-size: 0.76rem;
    color: #38bdf8;
    font-family: monospace;
  }
  .job-card-details {
    display: flex;
    gap: 16px;
    font-size: 0.78rem;
    color: #8da4d8;
  }
  .job-progress-container {
    width: 100%;
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
  }
  .job-progress-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.76rem;
    margin-bottom: 5px;
  }
  .progress-title {
    color: #94a3b8;
    font-weight: 500;
  }
  .progress-badge {
    color: #38bdf8;
    font-weight: 700;
    font-family: ui-monospace, monospace;
    font-size: 0.8rem;
  }
  .progress-track {
    width: 100%;
    height: 6px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 9999px;
    overflow: hidden;
  }
  .progress-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #0ea5e9, #10b981);
    border-radius: 9999px;
    transition: width 0.3s ease-in-out;
  }

  /* Queued Card Columns */
  .rank-column {
    display: flex;
    flex-direction: column;
    align-items: center;
    min-width: 44px;
  }
  .rank-number {
    font-size: 1.1rem;
    font-weight: 700;
    color: #94a3b8;
  }
  .rank-number.rank-next {
    color: #4ade80;
  }
  .next-pill {
    background: #166534;
    color: #bbf7d0;
    font-size: 0.62rem;
    font-weight: 800;
    padding: 1px 4px;
    border-radius: 4px;
    letter-spacing: 0.05em;
  }

  .job-main-info {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .job-badge-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .job-model-badge {
    background: #1e293b;
    border: 1px solid #334155;
    color: #f1f5f9;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 2px 8px;
    border-radius: 6px;
  }
  .job-model-badge.model-warm {
    border-color: rgba(249, 115, 22, 0.4);
    background: rgba(249, 115, 22, 0.12);
    color: #fdba74;
  }
  .job-model-badge.model-cold {
    border-color: rgba(56, 189, 248, 0.3);
    background: rgba(56, 189, 248, 0.08);
    color: #7dd3fc;
  }

  .queue-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
  }
  .queue-badge.prio-badge {
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.4);
    color: #f59e0b;
  }
  .queue-badge.starve-badge {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.35);
    color: #f87171;
  }
  .queue-badge.warm-badge-tag {
    background: rgba(249, 115, 22, 0.12);
    color: #fb923c;
    border: 1px solid rgba(249, 115, 22, 0.3);
  }

  .job-meta-row {
    display: flex;
    gap: 14px;
    font-size: 0.76rem;
    color: #64748b;
    align-items: center;
  }
  .job-id-mono {
    font-family: monospace;
    color: #94a3b8;
  }

  .job-action-column {
    display: flex;
    align-items: center;
  }
  .prio-toggle-btn {
    background: #1e263c;
    border: 1px solid #334063;
    color: #cbd5e1;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s ease;
  }
  .prio-toggle-btn:hover:not(:disabled) {
    background: rgba(245, 158, 11, 0.15);
    border-color: #f59e0b;
    color: #f59e0b;
  }
  .prio-toggle-btn.prio-active {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.4);
    color: #f59e0b;
  }
  .prio-toggle-btn.prio-active:hover:not(:disabled) {
    background: #1e263c;
    border-color: #475569;
    color: #94a3b8;
  }
</style>
