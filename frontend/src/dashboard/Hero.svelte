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
      ? 'Start a new project and configure your generative AI workflow.'
      : 'Pick up right where you left off and manage your local AI assets.',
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
      <button class="button button-primary" type="button" onclick={() => goto(resolve('/new-project'))}>
        <Icon name="plus" size={18} /><span>New project</span>
      </button>
      <a class="button button-secondary" href={resolve('/docs')}>
        <Icon name="help" size={18} /><span>Documentation</span>
      </a>
    </div>
  </div>
  <div class="hero-badge">
    <span class="status-dot"></span>
    <div><strong>2-Runner Unlimited</strong><span>Active up to 2 runners</span></div>
  </div>
</section>
