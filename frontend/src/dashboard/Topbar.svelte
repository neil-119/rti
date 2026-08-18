<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import AccountMenu from '$lib/components/AccountMenu.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';

  interface Props {
    onOpenMenu: () => void;
  }
  let { onOpenMenu }: Props = $props();
</script>

<header class="topbar">
  <div class="topbar-left">
    <button class="mobile-menu icon-button" type="button" aria-label="Open navigation" onclick={onOpenMenu}>
      <Icon name="menu" size={20} />
    </button>
  </div>
  <div class="topbar-actions">
    <AccountMenu />
  </div>
</header>
