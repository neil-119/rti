<script lang="ts">
  import { fade } from 'svelte/transition';
  import Icon from '$lib/components/Icon.svelte';
  import { sessionState } from '$lib/auth/session.svelte';
  import { authState, logout } from '$lib/auth/firebase.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';

  let displayName = $derived(authState.user?.displayName || authState.user?.email?.split('@')[0] || 'User');

  let open = $state(false);

  function toggle() {
    open = !open;
  }

  function close() {
    open = false;
  }

  async function handleSignOut() {
    close();
    try {
      await logout();
      goto(resolve('/login'));
    } catch (err) {
      console.error('Logout error', err);
    }
  }
</script>

<div class="account-menu-container">
  <button class="account-button" type="button" aria-label="Open account menu" aria-expanded={open} onclick={toggle}>
    <span>{displayName}</span><Icon name="chevron" size={15} />
  </button>

  {#if open}
    <div class="account-dropdown" transition:fade={{ duration: 150 }}>
      <!-- Backdrop for closing -->
      <div class="account-backdrop" role="button" tabindex="-1" onclick={close} aria-label="Close menu" onkeydown={(e) => { if (e.key === 'Escape') close(); }}></div>
      <div class="account-menu">
        <div class="account-menu-header">
          <span class="account-name">{displayName}</span>
        </div>
        <div class="account-menu-items">
          <button class="account-menu-item" type="button" onclick={handleSignOut}>
            <Icon name="close" size={16} />
            <span>Sign out</span>
          </button>
        </div>
      </div>
    </div>
  {/if}
</div>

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
</style>
