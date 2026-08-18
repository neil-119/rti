<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { creationOptions } from './data.js';
  import { showDashboardToast } from './toasts.svelte.ts';
</script>

<section class="panel section-panel create-panel" aria-labelledby="create-heading">
  <div class="section-heading">
    <div><span class="section-kicker">Quick start</span><h2 id="create-heading">Start creating</h2></div>
  </div>
  <div class="creation-grid">
    {#each creationOptions as item (item.title)}
      <button class="creation-card" type="button" onclick={() => showDashboardToast(`${item.title} generation is not implemented yet.`)}>
        <span class="creation-icon"><Icon name={item.icon} size={26} /></span>
        <span><strong>{item.title}</strong><small>{item.text}</small></span>
        <Icon name="arrow" size={17} className="creation-arrow" />
      </button>
    {/each}
  </div>
</section>
