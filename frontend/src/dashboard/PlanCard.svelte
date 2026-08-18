<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import PricingModal from './PricingModal.svelte';

  const features = [
    'Tenant-scoped runner records',
    'Bounded control metadata',
    'No model or asset transfer yet',
  ];

  let showPricing = $state(false);
</script>

<section class="panel compact-panel plan-panel" aria-labelledby="plan-heading">
  <div class="compact-heading">
    <div><span class="section-kicker">Current build</span><h2 id="plan-heading">Control-plane prototype</h2></div>
    <span class="plan-pill">Preview</span>
  </div>
  <p class="plan-copy">Project metadata and runner-control scaffolding without model execution.</p>
  <ul class="feature-list">
    {#each features as feature (feature)}
      <li><Icon name="check" size={16} /><span>{feature}</span></li>
    {/each}
  </ul>
  <div class="upgrade-note">
    <Icon name="crown" size={19} />
    <p><strong>Roadmap</strong><span>Runner login, transfers, model execution, and commercial plans remain future work.</span></p>
  </div>
  <button class="button button-plan" type="button" onclick={() => showPricing = true}>See roadmap preview</button>
</section>

<PricingModal open={showPricing} onClose={() => showPricing = false} />
