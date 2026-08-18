<script lang="ts">
  import { browser } from '$app/environment';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import '../app.css';
  import { authState, logout } from '../lib/auth/firebase.svelte';
  import { safeTarget } from '../lib/auth/safeTarget';
  import { createRtiApiClient } from '../lib/api/rti';
  import { sessionState, fetchSession, bootstrapTenant, selectTenant } from '../lib/auth/session.svelte';

  let { children } = $props();
  let signingOut = $state(false);
  let tenantName = $state('');

  const apiClient = createRtiApiClient();

  $effect(() => {
    if (!browser || authState.initializing) return;
    const path = page.url.pathname;
    if (authState.user) {
      if (!sessionState.data && !sessionState.loading && !sessionState.error) {
        fetchSession(apiClient);
      }
      return;
    }
    if (path === '/login') return;
    const target = safeTarget(path + page.url.search);
    if (target === '/') {
      goto(resolve('/login'));
    } else {
      goto(resolve(`/login?next=${encodeURIComponent(target)}`));
    }
  });

  async function handleSignOut() {
    if (signingOut) return;
    signingOut = true;
    try {
      await logout();
    } finally {
      signingOut = false;
    }
    goto(resolve('/login'));
  }

  async function handleBootstrap(e: SubmitEvent) {
    e.preventDefault();
    if (!tenantName.trim()) return;
    await bootstrapTenant(apiClient, tenantName);
  }
</script>



{#if !browser || authState.initializing || (authState.user && (sessionState.loading || (!sessionState.data && !sessionState.error)))}
  <div class="session-shell">
    <div class="session-card">
      <h2>Loading session…</h2>
    </div>
  </div>
{:else if authState.user && sessionState.error}
  <div class="session-shell">
    <div class="session-card">
      <h2>Error</h2>
      <p class="error">{sessionState.error}</p>
      <div class="action-row">
        <button class="submit" onclick={() => fetchSession(apiClient)}>Retry</button>
        <button class="secondary" onclick={handleSignOut} disabled={signingOut}>
          {signingOut ? 'Signing out…' : 'Sign Out'}
        </button>
      </div>
    </div>
  </div>
{:else if authState.user && sessionState.data && sessionState.data.memberships.length === 0}
  <div class="session-shell">
    <div class="session-card">
      <h2>Welcome to RTI Studio</h2>
      <p class="intro">Create your first workspace to get started.</p>
      <form onsubmit={handleBootstrap}>
        <label>
          Workspace Name
          <input type="text" bind:value={tenantName} required placeholder="My Workspace" disabled={sessionState.loading} />
        </label>
        <button class="submit" type="submit" disabled={sessionState.loading}>
          {sessionState.loading ? 'Creating…' : 'Create Workspace'}
        </button>
      </form>
    </div>
  </div>
{:else if authState.user && sessionState.data && !sessionState.selectedTenantId}
  <div class="session-shell">
    <div class="session-card">
      <h2>Select Workspace</h2>
      <p class="intro">Choose a workspace to continue.</p>
      <div class="tenant-list">
        {#each sessionState.data.memberships as membership (membership.tenant_id)}
          <button class="tenant-item" onclick={() => selectTenant(membership.tenant_id)}>
            <div class="tenant-name">{membership.tenant_name || membership.tenant_id}</div>
            <div class="tenant-role">{membership.role}</div>
          </button>
        {/each}
      </div>
    </div>
  </div>
{:else if authState.user || page.url.pathname === resolve('/login')}
  {@render children()}
{:else}
  <div class="session-shell" aria-live="polite">
    <div class="session-card">
      <h2>Redirecting to sign in…</h2>
    </div>
  </div>
{/if}

<style>
  .session-shell {
    min-height: 100vh;
    display: grid;
    place-items: center;
    padding: 24px;
    background:
      radial-gradient(circle at 80% 10%, rgba(80, 47, 176, 0.22), transparent 26rem),
      radial-gradient(circle at 15% 90%, rgba(0, 130, 255, 0.14), transparent 30rem),
      #050711;
    color: #f7f8fc;
    font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  .session-card {
    width: 100%;
    max-width: 420px;
    padding: 40px 36px;
    border: 1px solid rgba(146, 157, 193, 0.17);
    border-radius: 22px;
    background: rgba(11, 15, 28, 0.9);
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
  }
  h2 {
    margin: 0 0 8px;
    font-size: 1.5rem;
    font-weight: 700;
  }
  .intro {
    margin: 0 0 28px;
    color: #b8c1dc;
    line-height: 1.6;
  }
  form {
    display: grid;
    gap: 16px;
  }
  label {
    display: grid;
    gap: 6px;
    color: #c1c6d8;
    font-size: 0.875rem;
  }
  input {
    padding: 12px 14px;
    border: 1px solid rgba(146, 157, 193, 0.22);
    border-radius: 12px;
    background: #0a0e1c;
    color: #f7f8fc;
    font: inherit;
  }
  input:focus-visible {
    outline: 2px solid #a978ff;
    outline-offset: 2px;
  }
  .error {
    margin: 0;
    color: #ff7a8a;
    font-size: 0.875rem;
    line-height: 1.5;
  }
  .submit {
    margin-top: 4px;
    background: #8f4dff;
    color: #ffffff;
    padding: 12px 16px;
    border: 0;
    border-radius: 12px;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }
  .submit:hover {
    background: #a978ff;
  }
  .submit:disabled {
    cursor: not-allowed;
    opacity: 0.6;
  }
  .action-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 24px;
  }
  .secondary {
    background: transparent;
    color: #f7f8fc;
    padding: 12px 16px;
    border: 1px solid rgba(146, 157, 193, 0.4);
    border-radius: 12px;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }
  .secondary:hover {
    background: rgba(146, 157, 193, 0.1);
  }
  .secondary:disabled {
    cursor: not-allowed;
    opacity: 0.6;
  }
  .tenant-list {
    display: grid;
    gap: 12px;
  }
  .tenant-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 16px;
    border: 1px solid rgba(146, 157, 193, 0.22);
    border-radius: 12px;
    background: #0a0e1c;
    color: #f7f8fc;
    font: inherit;
    cursor: pointer;
    transition: background 0.2s, border-color 0.2s;
  }
  .tenant-item:hover {
    background: #111827;
    border-color: #a978ff;
  }
  .tenant-name {
    font-weight: 600;
  }
  .tenant-role {
    font-size: 0.8rem;
    color: #b8c1dc;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
</style>
