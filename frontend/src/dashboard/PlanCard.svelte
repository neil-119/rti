<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import PricingModal from './PricingModal.svelte';

  const features = [
    'Unlimited local AI generation',
    '1 active runner',
    'Zero cloud hosting required',
  ];

  let showPricing = $state(false);
</script>

<section class="panel compact-panel plan-panel" aria-labelledby="plan-heading">
  <div class="compact-heading">
    <div><span class="section-kicker">Current Plan</span><h2 id="plan-heading">Single Unlimited</h2></div>
    <span class="plan-pill active-pill">Active</span>
  </div>
  <p class="plan-copy">Unlimited local AI generation for 1 active runner. Subject to fair-use policy.</p>
  <ul class="feature-list">
    {#each features as feature (feature)}
      <li><Icon name="check" size={16} /><span>{feature}</span></li>
    {/each}
  </ul>
  <div class="upgrade-note">
    <Icon name="crown" size={19} />
    <p><strong>Support RTI</strong><span>Unlock more runners and early access via Patreon.</span></p>
  </div>
  <button class="button button-plan" type="button" onclick={() => showPricing = true}>See upgrade options</button>
</section>

<PricingModal open={showPricing} onClose={() => showPricing = false} />
