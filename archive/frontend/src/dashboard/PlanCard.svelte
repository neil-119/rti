<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { supporterState } from '$lib/auth/session.svelte';
  import PricingModal from './PricingModal.svelte';

  const features = [
    'Self-hosted version does not cap limits (unlimited local generation)',
    'Patreon-supported free cloud version subject to reasonable usage limits',
    'No runner limits — connect any machine',
    'Zero cloud subscriptions or paywalls',
  ];

  let showSupportModal = $state(false);
</script>

<section class="panel compact-panel plan-panel" aria-labelledby="plan-heading">
  <div class="compact-heading">
    <div>
      <span class="section-kicker">Software License</span>
      <h2 id="plan-heading">100% Free & Open Source</h2>
    </div>
    {#if supporterState.isSupporter}
      <span class="plan-pill supporter-pill">💎 Supporter</span>
    {:else}
      <span class="plan-pill active-pill">Free Forever</span>
    {/if}
  </div>
  <p class="plan-copy">
    RTI has no paywalls or tiered limits. The self-hosted version does not cap limits, while the Patreon-supported free cloud version is subject to reasonable usage limits.
  </p>
  <ul class="feature-list">
    {#each features as feature (feature)}
      <li><Icon name="check" size={16} /><span>{feature}</span></li>
    {/each}
  </ul>
  <div class="upgrade-note {supporterState.isSupporter ? 'supporter-active-note' : ''}">
    <Icon name="crown" size={19} />
    <p>
      {#if supporterState.isSupporter}
        <strong>Patreon Supporter Active</strong>
        <span>Thank you for keeping RTI servers online! Free cloud tier has reasonable usage limits; self-hosted has no caps.</span>
      {:else}
        <strong>(Optional) Support RTI on Patreon</strong>
        <span>Help cover cloud hosting, join our private Discord, and vote on features. Free cloud version has reasonable usage limits.</span>
      {/if}
    </p>
  </div>
  <button class="button button-plan" type="button" onclick={() => showSupportModal = true}>
    {supporterState.isSupporter ? '⭐ View Supporter Perks' : '❤️ (Optional) Support on Patreon'}
  </button>
</section>

<PricingModal open={showSupportModal} onClose={() => showSupportModal = false} />

<style>
  .supporter-pill {
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.25), rgba(249, 115, 22, 0.25)) !important;
    border: 1px solid rgba(234, 179, 8, 0.5) !important;
    color: #fde047 !important;
    font-weight: 700;
  }
  .supporter-active-note {
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.12), rgba(249, 115, 22, 0.12)) !important;
    border-color: rgba(234, 179, 8, 0.3) !important;
  }
  .supporter-active-note strong {
    color: #fef08a !important;
  }
</style>
