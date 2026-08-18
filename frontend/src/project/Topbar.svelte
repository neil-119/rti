<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import AccountMenu from '$lib/components/AccountMenu.svelte';
  import { state, sceneFromScratch, toggleAssistant, prototype } from './state.svelte.ts';
</script>

<header class="topbar">
  <div class="breadcrumbs">
    <button class="icon-button mobile-project-toggle" onclick={prototype}><Icon name="list" size={17} /></button>
    <span>Projects</span><Icon name="chevron" size={13} /><strong>{state.projectName}</strong><span class="pill">Active</span>
  </div>
  <div class="topbar-actions">
    <input class="search" placeholder="Search project…" />
    <button class="icon-button mobile-assistant-toggle" onclick={toggleAssistant}><Icon name="chat" size={16} /></button>
    <button class="button primary small" onclick={sceneFromScratch}>New <Icon name="down" size={13} /></button>
    <AccountMenu />
  </div>
</header>
