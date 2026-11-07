<script lang="ts">
  import { fade } from 'svelte/transition';
  import Icon from '$lib/components/Icon.svelte';
  import { sessionState, supporterState } from '$lib/auth/session.svelte';
  import { authState, logout } from '$lib/auth/firebase.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import PricingModal from '../../dashboard/PricingModal.svelte';

  let displayName = $derived(authState.user?.displayName || authState.user?.email?.split('@')[0] || 'User');

  let open = $state(false);
  let showSupportModal = $state(false);

  function toggle() {
    open = !open;
  }

  function close() {
    open = false;
  }

  async function handleSignOut() {
    close();
    try {
      supporterState.reset();
      await logout();
      goto(resolve('/login'));
    } catch (err) {
      console.error('Logout error', err);
    }
  }
</script>

<div class="account-menu-container">
  <button class="account-button {supporterState.isSupporter ? 'is-supporter' : ''}" type="button" aria-label="Open account menu" aria-expanded={open} onclick={toggle}>
    <span>{displayName}</span>
    {#if supporterState.isSupporter}
      <span class="supporter-pill" title="Local preview only (Patreon verification not connected)"><Icon name="crown" size={12} /> Supporter (Preview)</span>
    {/if}
    <Icon name="chevron" size={15} />
  </button>

  {#if open}
    <div class="account-dropdown" transition:fade={{ duration: 150 }}>
      <!-- Backdrop for closing -->
      <div class="account-backdrop" role="button" tabindex="-1" onclick={close} aria-label="Close menu" onkeydown={(e) => { if (e.key === 'Escape') close(); }}></div>
      <div class="account-menu">
        <div class="account-menu-header">
          <span class="account-name">{displayName}</span>
          {#if supporterState.isSupporter}
            <div class="supporter-badge-card">
              <Icon name="crown" size={15} />
              <div>
                <strong>Supporter Badge Preview</strong>
                <p>Local preview only (Patreon verification not connected)</p>
              </div>
            </div>
          {/if}
        </div>
        <div class="account-menu-items">
          <button class="account-menu-item" type="button" onclick={() => { close(); showSupportModal = true; }}>
            <Icon name="heart" size={16} />
            <span>{supporterState.isSupporter ? 'Supporter Perks & Discord' : '(Optional) Support on Patreon'}</span>
          </button>
          <button class="account-menu-item" type="button" onclick={() => supporterState.toggle()}>
            <Icon name="crown" size={16} />
            <span>{supporterState.isSupporter ? 'Simulate Standard User' : 'Simulate Patreon Supporter'}</span>
          </button>
          <div class="dropdown-divider"></div>
          <button class="account-menu-item" type="button" onclick={handleSignOut}>
            <Icon name="close" size={16} />
            <span>Sign out</span>
          </button>
        </div>
      </div>
    </div>
  {/if}
</div>

<PricingModal open={showSupportModal} onClose={() => showSupportModal = false} />

<style>
  .account-menu-container {
    position: relative;
  }
  .account-button {
    display: flex;
    align-items: center;
    gap: 6px;
    height: 32px;
    padding: 0 10px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.03);
    color: var(--text);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background 150ms ease, border-color 150ms ease;
  }
  .account-button:hover,
  .account-button[aria-expanded="true"] {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.15);
  }
  .account-dropdown {
    position: absolute;
    top: 100%;
    right: 0;
    margin-top: 8px;
    z-index: 100;
  }
  .account-backdrop {
    position: fixed;
    inset: 0;
    z-index: -1;
  }
  .account-menu {
    width: 200px;
    background: #0d111c;
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    overflow: hidden;
  }
  .account-menu-header {
    padding: 12px 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .account-name {
    font-size: 14px;
    font-weight: 600;
    color: #fff;
  }

  .account-menu-items {
    padding: 6px;
  }
  .account-menu-item {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    padding: 8px 10px;
    border: none;
    border-radius: 6px;
    background: transparent;
    color: var(--text);
    font-size: 13px;
    font-weight: 500;
    text-align: left;
    cursor: pointer;
    transition: background 150ms ease, color 150ms ease;
  }
  .account-menu-item:hover {
    background: rgba(255, 255, 255, 0.06);
    color: #fff;
  }
  .is-supporter {
    border-color: rgba(234, 179, 8, 0.4);
    background: rgba(234, 179, 8, 0.08);
  }
  .supporter-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.25), rgba(249, 115, 22, 0.25));
    border: 1px solid rgba(234, 179, 8, 0.5);
    border-radius: 10px;
    color: #fde047;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }
  .supporter-badge-card {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 6px;
    padding: 8px 10px;
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.15), rgba(249, 115, 22, 0.15));
    border: 1px solid rgba(234, 179, 8, 0.3);
    border-radius: 8px;
    color: #fef08a;
  }
  .supporter-badge-card strong {
    display: block;
    font-size: 11px;
    color: #fef08a;
  }
  .supporter-badge-card p {
    margin: 0;
    font-size: 10px;
    color: rgba(254, 240, 138, 0.8);
  }
  .dropdown-divider {
    height: 1px;
    background: rgba(255, 255, 255, 0.07);
    margin: 4px 0;
  }
</style>
