<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';

  interface Props {
    view: string;
  }
  let { view }: Props = $props();

  const supporting = $derived(
    view === 'new'
      ? 'Organize project hierarchy and prepare bounded control-plane work for your own runners.'
      : 'Pick up your project metadata and runner-control workflow without claiming model execution.',
  );
</script>

<section class="hero panel" aria-labelledby="hero-title">
  <div class="hero-art" role="img" aria-label="Fantasy and science-fiction worlds colliding around a creator"></div>
  <div class="hero-scrim"></div>
  <div class="hero-content">
    <span class="hero-kicker">Local-first project planning</span>
    <h1 id="hero-title">Be your own <span>studio.</span></h1>
    <p>{supporting}</p>
    <div class="hero-actions">
      <button class="button button-primary" type="button" onclick={() => showDashboardToast('Model generation is not implemented yet.')}>
        <Icon name="sparkles" size={18} /><span>Generation preview</span>
      </button>
      <button class="button button-secondary" type="button" onclick={() => goto(resolve('/new-project'))}>
        <Icon name="folder" size={18} /><span>New project</span>
      </button>
    </div>
  </div>
  <div class="hero-badge">
    <span class="status-dot"></span>
    <div><strong>Runner control plane</strong><span>Desktop authentication and model execution are not implemented</span></div>
  </div>
</section>
