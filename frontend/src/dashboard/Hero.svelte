<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { supporterState } from '$lib/auth/session.svelte';
  import PricingModal from './PricingModal.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';

  interface Props {
    view: string;
  }
  let { view }: Props = $props();

  let showSupportModal = $state(false);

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

  <!-- svelte-ignore a11y_interactive_supports_focus -->
  <div
    class="hero-badge {supporterState.isSupporter ? 'supporter-hero-badge' : ''}"
    role="button"
    tabindex="0"
    onclick={() => showSupportModal = true}
    onkeydown={(e) => { if (e.key === 'Enter' || e.key === ' ') showSupportModal = true; }}
    title="Click to view software details and Patreon perks"
  >
    <span class="status-dot {supporterState.isSupporter ? 'supporter-dot' : ''}"></span>
    <div>
      {#if supporterState.isSupporter}
        <strong>💎 Patreon Supporter</strong><span>Thank you for your support!</span>
      {:else}
        <strong>100% Free Software</strong><span>(Optional) Support on Patreon</span>
      {/if}
    </div>
  </div>
</section>

<PricingModal open={showSupportModal} onClose={() => showSupportModal = false} />

<style>
  .hero-badge {
    cursor: pointer;
    transition: transform 0.15s ease, background 0.15s ease, border-color 0.15s ease;
  }
  .hero-badge:hover {
    transform: translateY(-2px);
    border-color: rgba(255, 255, 255, 0.25);
  }
  .supporter-hero-badge {
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.18), rgba(249, 115, 22, 0.18)) !important;
    border: 1px solid rgba(234, 179, 8, 0.45) !important;
  }
  .supporter-hero-badge strong {
    color: #fef08a !important;
  }
  .supporter-dot {
    background: #fde047 !important;
    box-shadow: 0 0 10px #fde047 !important;
  }
</style>
