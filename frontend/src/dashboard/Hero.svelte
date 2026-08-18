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
      ? 'Create cinematic worlds, memorable characters, and production-ready media using the computers you already own.'
      : 'Pick up where you left off, create the next shot, and keep your entire production moving on your own machines.',
  );
</script>

<section class="hero panel" aria-labelledby="hero-title">
  <div class="hero-art" role="img" aria-label="Fantasy and science-fiction worlds colliding around a creator"></div>
  <div class="hero-scrim"></div>
  <div class="hero-content">
    <span class="hero-kicker">Local-first AI creation</span>
    <h1 id="hero-title">Be your own <span>studio.</span></h1>
    <p>{supporting}</p>
    <div class="hero-actions">
      <button class="button button-primary" type="button" onclick={() => showDashboardToast('Opening the creation workspace...')}>
        <Icon name="sparkles" size={18} /><span>Create something</span>
      </button>
      <button class="button button-secondary" type="button" onclick={() => goto(resolve('/new-project'))}>
        <Icon name="folder" size={18} /><span>New project</span>
      </button>
    </div>
  </div>
  <div class="hero-badge">
    <span class="status-dot"></span>
    <div><strong>Solo Unlimited</strong><span>Unlimited compatible local generations</span></div>
  </div>
</section>
