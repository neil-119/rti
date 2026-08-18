<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { showDashboardToast } from './toasts.svelte.ts';

  const steps = [
    { icon: 'download', number: '1', title: 'Install Runner', text: 'Download and install RTI Runner on a compatible computer.' },
    { icon: 'cpu', number: '2', title: 'Connect and optimize', text: 'RTI detects your hardware and prepares the right local capabilities.' },
    { icon: 'sparkles', number: '3', title: 'Start creating', text: 'Open the studio and turn your ideas into images, clips, and sequences.' },
  ];
</script>

<section class="panel section-panel onboarding-panel" aria-labelledby="onboarding-heading">
  <div class="section-heading">
    <div><span class="section-kicker">First run</span><h2 id="onboarding-heading">Get started in 3 simple steps</h2></div>
  </div>
  <div class="step-grid">
    {#each steps as step}
      <article class="step-card">
        <div class="step-top"><span class="step-number">{step.number}</span><span class="step-icon"><Icon name={step.icon} size={24} /></span></div>
        <h3>{step.title}</h3>
        <p>{step.text}</p>
      </article>
    {/each}
  </div>
  <button class="link-button centered-link" type="button" onclick={() => showDashboardToast('Opening the getting-started guide...')}>
    Learn more about RTI <Icon name="arrow" size={14} />
  </button>
</section>
