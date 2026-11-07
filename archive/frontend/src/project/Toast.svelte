<script lang="ts">
  import { projectToasts } from './toasts.svelte.ts';
</script>

<div class="toast-region" aria-live="polite" aria-atomic="true">
  {#each projectToasts as toast (toast.id)}
    <div class="toast"><strong>{toast.title}</strong><span>{toast.message}</span></div>
  {/each}
</div>
