<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { supporterState } from '$lib/auth/session.svelte';
  import PricingModal from '../dashboard/PricingModal.svelte';
  import { resolve } from '$app/paths';

  const nav = [
    ['home', 'Home', '/'],
    ['folder', 'Projects', '/projects'],
    ['image', 'Assets', '/assets'],
    ['monitor', 'Runners', '/runners'],
    ['chat', 'AI Chat', '/chat'],
    ['settings', 'Settings', '/settings'],
  ];

  let showSupportModal = $state(false);
</script>

<aside class="global-sidebar">
  <a class="brand" href={resolve('/')}><span>RTI</span></a>
  <div class="brand-tagline">Your studio. Your power.</div>
  <nav class="nav">
    {#each nav as [iconName, label, href] (label)}
      <a class="nav-item {label === 'Projects' ? 'active' : ''}" href={href}>
        <Icon name={iconName} size={18} /><span>{label}</span>{#if label === 'AI Chat'}<b class="nav-badge">BETA</b>{/if}
      </a>
    {/each}
  </nav>
  <div class="sidebar-spacer"></div>
  <div class="plan-mini {supporterState.isSupporter ? 'supporter-mini' : ''}">
    <span>{supporterState.isSupporter ? 'Supporter' : 'License'}</span>
    <strong>{supporterState.isSupporter ? '💎 Patreon Supporter' : '100% Free Software'}</strong>
    <p>{supporterState.isSupporter ? 'Thank you for your support!' : 'Free & open source forever'}</p>
    <button class="button secondary small" type="button" onclick={() => showSupportModal = true}>
      {supporterState.isSupporter ? 'Supporter Perks' : '(Optional) Support on Patreon'}
    </button>
  </div>
</aside>

<PricingModal open={showSupportModal} onClose={() => showSupportModal = false} />

<style>
  .supporter-mini {
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.12), rgba(249, 115, 22, 0.12)) !important;
    border: 1px solid rgba(234, 179, 8, 0.3) !important;
  }
  .supporter-mini strong {
    color: #fef08a !important;
  }
</style>
