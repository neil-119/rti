<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import { sessionState, selectTenant } from '$lib/auth/session.svelte';

  interface Props {
    view?: string;
    isOpen?: boolean;
    onClose: () => void;
  }
  let { view, isOpen, onClose }: Props = $props();

  const items = [
    { icon: 'home', label: 'Home', href: '/' },
    { icon: 'sparkles', label: 'Create', href: '/new-project' },
    { icon: 'folder', label: 'Projects', href: '/projects' },
    { icon: 'image', label: 'Assets', href: '/assets' },
    { icon: 'monitor', label: 'Runners', href: '/runners' },
    { icon: 'settings', label: 'Settings', href: '/settings' },
  ] as const;

  function nav(): void {
    onClose();
  }
</script>

<aside class="sidebar" class:is-open={isOpen} id="sidebar" aria-label="Primary navigation">
  <div class="brand-row">
    <a class="brand" href={resolve('/')} aria-label="RTI home"><span>RTI</span></a>
    <button class="sidebar-close icon-button" type="button" onclick={onClose} aria-label="Close navigation">
      <Icon name="close" size={20} />
    </button>
  </div>

  {#if sessionState.data?.memberships && sessionState.data.memberships.length > 0}
    <div class="tenant-selector-wrapper">
      <select class="tenant-selector" value={sessionState.selectedTenantId} onchange={(e) => selectTenant(e.currentTarget.value)}>
        {#each sessionState.data.memberships as membership (membership.tenant_id)}
          <option value={membership.tenant_id}>
            {membership.tenant_name || membership.tenant_id}
          </option>
        {/each}
      </select>
    </div>
  {/if}

  <p class="brand-tagline">Your machine. Your studio.</p>
  <nav class="nav-stack">
    {#each items as item (item.label)}
      <a
        class="nav-item {page.url.pathname === resolve(item.href) || (item.href !== '/' && page.url.pathname.startsWith(resolve(item.href))) ? 'is-active' : ''}"
        href={resolve(item.href)}
        aria-current={page.url.pathname === resolve(item.href) ? 'page' : 'false'}
        onclick={nav}
      >
        <Icon name={item.icon} size={19} />
        <span>{item.label}</span>
      </a>
    {/each}
  </nav>
  <div class="sidebar-spacer"></div>
  <a class="nav-item nav-item-muted {page.url.pathname.startsWith(resolve('/docs')) ? 'is-active' : ''}" href={resolve('/docs')} onclick={nav}>
    <Icon name="help" size={19} />
    <span>Docs</span>
  </a>
</aside>

<style>
  .tenant-selector-wrapper {
    padding: 0 16px;
    margin-top: 8px;
    margin-bottom: 8px;
  }
  .tenant-selector {
    width: 100%;
    padding: 6px 10px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.05);
    color: var(--text);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }
  .tenant-selector:focus {
    outline: none;
    border-color: rgba(255, 255, 255, 0.2);
  }
  .tenant-selector option {
    background: #0d111c;
    color: #fff;
  }
</style>
