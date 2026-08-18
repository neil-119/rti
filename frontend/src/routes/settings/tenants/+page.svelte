<script lang="ts">
  import { createRtiApiClient } from '$lib/api/rti';
  import { sessionState, clearSession } from '$lib/auth/session.svelte';
  import AppShell from '$lib/components/AppShell.svelte';
  
  const apiClient = createRtiApiClient();

  let confirmingId = $state<string | null>(null);
  let isCheckboxChecked = $state(false);
  let confirmationText = $state('');

  function startDelete(id: string) {
    confirmingId = id;
    isCheckboxChecked = false;
    confirmationText = '';
  }

  function cancelDelete() {
    confirmingId = null;
    isCheckboxChecked = false;
    confirmationText = '';
  }

  async function performDelete(id: string) {
    try {
      await apiClient.deleteTenant(id);
      clearSession();
      window.location.reload();
    } catch (err) {
      console.error('Failed to delete tenant', err);
      alert('Failed to delete tenant');
    }
  }
</script>

<AppShell>
  <div class="tenants-page">
    <h1>Tenants</h1>
    <p>Manage your workspaces here.</p>

  <div class="tenants-list">
    {#if sessionState.data?.memberships}
      {#each sessionState.data.memberships as membership (membership.tenant_id)}
        <div class="tenant-card">
          <div class="tenant-info">
            <strong>{membership.tenant_name || membership.tenant_id}</strong>
            <span class="role">{membership.role}</span>
          </div>
          
          {#if confirmingId === membership.tenant_id}
            <div class="confirmation-flow">
              <label class="checkbox-label">
                <input type="checkbox" bind:checked={isCheckboxChecked} />
                I understand this is permanent and irrecoverable
              </label>
              
              {#if isCheckboxChecked}
                <div class="second-step">
                  <p>Type "yes" or the tenant name to confirm:</p>
                  <input type="text" bind:value={confirmationText} placeholder="yes" />
                  <div class="actions">
                    <button class="btn danger" disabled={confirmationText !== 'yes' && confirmationText !== (membership.tenant_name || membership.tenant_id)} onclick={() => performDelete(membership.tenant_id)}>
                      Permanently Delete
                    </button>
                    <button class="btn" onclick={cancelDelete}>Cancel</button>
                  </div>
                </div>
              {:else}
                <div class="actions">
                  <button class="btn" onclick={cancelDelete}>Cancel</button>
                </div>
              {/if}
            </div>
          {:else}
            <button class="btn danger" onclick={() => startDelete(membership.tenant_id)}>Delete Tenant</button>
          {/if}
        </div>
      {/each}
    {:else}
      <p>No tenants found.</p>
      {/if}
    </div>
  </div>
</AppShell>

<style>
  .tenants-page {
    padding: 24px;
    max-width: 800px;
    margin: 0 auto;
    color: #f7f8fc;
  }
  h1 {
    font-size: 1.5rem;
    margin-bottom: 8px;
  }
  p {
    color: #b8c1dc;
    margin-bottom: 24px;
  }
  .tenants-list {
    display: grid;
    gap: 16px;
  }
  .tenant-card {
    background: #111827;
    border: 1px solid rgba(146, 157, 193, 0.22);
    border-radius: 12px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .tenant-info {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .role {
    font-size: 0.8rem;
    color: #b8c1dc;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .confirmation-flow {
    background: rgba(255, 122, 138, 0.1);
    border: 1px solid rgba(255, 122, 138, 0.3);
    border-radius: 8px;
    padding: 16px;
    display: grid;
    gap: 12px;
  }
  .checkbox-label {
    display: flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
  }
  .second-step {
    display: grid;
    gap: 12px;
  }
  .second-step p {
    margin: 0;
    color: #f7f8fc;
    font-size: 0.9rem;
  }
  .second-step input[type="text"] {
    padding: 8px 12px;
    border: 1px solid rgba(146, 157, 193, 0.22);
    border-radius: 6px;
    background: #0a0e1c;
    color: #f7f8fc;
    font: inherit;
  }
  .actions {
    display: flex;
    gap: 8px;
  }
  .btn {
    padding: 8px 16px;
    border-radius: 6px;
    border: 1px solid rgba(146, 157, 193, 0.22);
    background: transparent;
    color: #f7f8fc;
    cursor: pointer;
    font-weight: 500;
  }
  .btn:hover {
    background: rgba(255, 255, 255, 0.1);
  }
  .btn.danger {
    background: #ff4d4f;
    border-color: #ff4d4f;
    color: white;
  }
  .btn.danger:hover {
    background: #ff7875;
    border-color: #ff7875;
  }
  .btn.danger:disabled {
    background: #5c2020;
    border-color: #5c2020;
    color: #999;
    cursor: not-allowed;
  }
</style>
