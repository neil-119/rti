<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { toasts } from './state.svelte.ts';
</script>

<div class="toast-region" aria-live="polite" aria-atomic="true">
  {#each toasts as toast (toast.id)}
    <div class="toast">
      <span class="toast-icon"><Icon name={toast.kind === 'error' ? 'info' : 'check'} size={18} /></span>
      <div><strong>{toast.title}</strong><span>{toast.message}</span></div>
    </div>
  {/each}
</div>
