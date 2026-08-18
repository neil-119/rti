<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';

  const features = [
    'Use up to 2 runners',
    'Standard local model recipes',
    'Local asset storage',
  ];
</script>

<section class="panel compact-panel plan-panel" aria-labelledby="plan-heading">
  <div class="compact-heading">
    <div><span class="section-kicker">Current plan</span><h2 id="plan-heading">Solo Unlimited</h2></div>
    <span class="plan-pill">Active</span>
  </div>
  <p class="plan-copy">Unlimited compatible local generations on your machines.</p>
  <ul class="feature-list">
    {#each features as feature}
      <li><Icon name="check" size={16} /><span>{feature}</span></li>
    {/each}
  </ul>
  <div class="upgrade-note">
    <Icon name="crown" size={19} />
    <p><strong>Need more?</strong><span>Upgrade for additional runners, premium usage credits, and cloud storage.</span></p>
  </div>
  <button class="button button-plan" type="button" onclick={() => showDashboardToast('Opening plan options...')}>See upgrade options</button>
</section>
