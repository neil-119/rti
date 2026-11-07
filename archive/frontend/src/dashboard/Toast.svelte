<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { dashboardToasts } from './toasts.svelte.ts';
</script>

<div class="toast-region" aria-live="polite" aria-atomic="true">
  {#each dashboardToasts as toast (toast.id)}
    <div class="toast {toast.visible ? 'is-visible' : ''}">
      <Icon name="check" size={18} />
      <span>{toast.message}</span>
    </div>
  {/each}
</div>
