<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { resolve } from '$app/paths';

  const nav = [
    ['home', 'Home', '/'],
    ['folder', 'Projects', '/projects'],
    ['image', 'Assets', '/assets'],
    ['monitor', 'Runners', '/runners'],
    ['chat', 'AI Chat', '/chat'],
    ['settings', 'Settings', '/settings'],
  ];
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
  <div class="plan-mini">
    <span>Plan</span><strong>2-Runner Unlimited</strong><p>Up to 2 runners</p>
    <a class="button secondary small" href="/settings">Upgrade Plan</a>
  </div>
</aside>
