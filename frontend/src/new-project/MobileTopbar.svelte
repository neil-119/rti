<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { showToast } from './state.svelte.ts';

  interface Props {
    onOpenMenu: () => void;
  }
  let { onOpenMenu }: Props = $props();
</script>

<header class="mobile-topbar">
  <button class="mobile-menu icon-button" type="button" onclick={onOpenMenu} aria-label="Open navigation">
    <Icon name="menu" size={21} />
  </button>
  <span class="mobile-brand">RTI</span>
  <button class="icon-button" type="button" onclick={() => showToast('Prototype link', 'This destination will be connected in a later implementation pass.')} aria-label="Help">
    <Icon name="help" size={20} />
  </button>
</header>
